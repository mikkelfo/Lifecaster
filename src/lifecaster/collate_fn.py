"""Implements all collate functionality"""

import torch

from lifecaster.collate_utils import calc_age_from_abspos, find_censor_idx


class Collate:
    """Implements the core collate functions"""

    def __init__(self, max_seqlen, background_length, padding_token_id=0):
        self.max_seqlen = max_seqlen
        self.truncate_length = max_seqlen - background_length
        self.background_length = background_length
        self.background_present = int(background_length > 0)
        self.padding_token_id = padding_token_id
        self.data_keys = ["event", "age", "abspos", "segment"]

    def __call__(self, batch: dict) -> dict:
        """Main function that includes all processing"""
        batch = self.pre_main(batch)

        output = self.main(batch)
        output = self.post_main(output, batch)
        return output

    def pre_main(self, batch):
        """Pre-processes batch before going into main"""
        return batch

    def post_main(self, output, batch):
        """Post-processes output"""
        output["attn_mask"] = output["event"] != self.padding_token_id
        return output

    @staticmethod
    def gather_person(batch: dict, idx: int):
        """Gathers a dict[key, val[idx]]"""
        return {key: val[idx] for key, val in batch.items()}

    def main(self, batch: dict[str, list[dict]]) -> dict:
        """The main processing function"""
        output = {key: [] for key in self.data_keys}

        for i in range(len(batch["data"])):
            person = self.gather_person(batch, i)
            indv = self.process_person(person)
            for key, v in indv.items():
                output[key].append(v)

        for key in self.data_keys:
            output[key] = self.pad(output[key], padding_value=self.padding_token_id)

        return output

    def process_person(self, person):
        """Handles all person-specific processsing"""
        person = self.truncate_person(person, self.truncate_length)
        return self.flatten_person(person)

    def truncate_person(self, person, truncate_length: int):
        """Truncates the person's events to fit `truncate_length` tokens"""
        trunc_idx = self.find_truncation_idx(
            person["event_lengths"], truncate_length=truncate_length
        )
        person["data"] = {
            key: self.truncate(seq, trunc_idx) for key, seq in person["data"].items()
        }
        person["event_lengths"] = self.truncate(person["event_lengths"], trunc_idx)
        return person

    def flatten_person(self, person):
        """Flattens events into tokens; segment = event index + 1 (0 = padding)"""
        output = {
            key: self.flatten(person["data"][key])
            for key in self.data_keys
            if key != "segment"
        }
        output["segment"] = self.flatten(
            [
                [sid for _ in range(n_tokens)]
                for sid, n_tokens in enumerate(person["event_lengths"], start=1)
            ]
        )
        return output

    @staticmethod
    def find_truncation_idx(event_lengths: list[int], truncate_length: int) -> int:
        """Find the trucation index"""
        total = 0
        i = len(event_lengths)
        for count in reversed(event_lengths):
            if total + count > truncate_length:
                break
            total += count
            i -= 1
        return i

    def truncate(self, seq: list, idx: int) -> list:
        """Truncates `seq` based on `idx`, keeping background if present"""
        if idx == 0:
            return seq
        return seq[: self.background_present] + seq[idx:]

    @staticmethod
    def flatten(seq: list[list]) -> list:
        """Flattens `seq`"""
        return [e for sublist in seq for e in sublist]

    @staticmethod
    def pad(
        sequence: list, dtype: torch.dtype | None = None, **pad_kwargs
    ) -> torch.Tensor:
        """Pads the sequence (using pad_kwargs) converts to tensor"""
        # Convert to tensors and pad with dtype conversion
        sequences = [torch.as_tensor(seq, dtype=dtype) for seq in sequence]
        return torch.nn.utils.rnn.pad_sequence(
            sequences,
            batch_first=True,
            **pad_kwargs,
        ).to(dtype)


class AutoregressiveCollate(Collate):
    """Standard collate with Autoregressive shift"""

    def post_main(self, output, batch):
        output = self.adapt_to_AR(output)
        return super().post_main(output, batch)

    def adapt_to_AR(self, output):
        """Defines targets (next token) and removes last token in data keys"""
        output["target"] = output["event"][:, 1:]
        output["target"] = output["target"].masked_fill(output["target"] == 0, -100)
        for feature in self.data_keys:
            output[feature] = output[feature][:, :-1]
        return output


class OutcomeCollate(Collate):
    """Standard collate with added outcome_info"""

    def post_main(self, output, batch):
        output = self._add_outcome_info(output, batch["outcome_info"])
        return super().post_main(output, batch)

    def _add_outcome_info(self, output: dict, outcome_info: list[dict]) -> dict:
        output["person_id"] = [out["person_id"] for out in outcome_info]
        output["outcome"] = torch.tensor([out["outcome"] for out in outcome_info])
        return output


class CensorCollate(OutcomeCollate):
    """OutcomeCollate with censoring"""

    def pre_main(self, batch):
        batch = self._censor_data(batch)
        return super().pre_main(batch)

    def _censor_data(self, batch):
        for i in range(len(batch["data"])):
            censor_idx = find_censor_idx(
                abspos=batch["data"][i]["abspos"],
                censor=batch["outcome_info"][i]["censor"],
            )
            batch["data"][i] = {
                key: value[:censor_idx] for key, value in batch["data"][i].items()
            }
            batch["event_lengths"][i] = batch["event_lengths"][i][:censor_idx]
        return batch


class PredictCollate(OutcomeCollate):
    """Standard collate with PREDICT tokens"""

    def __init__(
        self,
        max_seqlen,
        background_length,
        prediction_windows: list,
        padding_token_id=0,
        predict_token_id: int = 1,
    ):
        super().__init__(
            max_seqlen=max_seqlen,
            background_length=background_length,
            padding_token_id=padding_token_id,
        )
        self.predict_token_id = predict_token_id
        self.prediction_windows = torch.as_tensor(prediction_windows)

    def process_person(self, person):
        # Truncate first, leaving room for the PREDICT tokens so none are cut
        n_predict = len(person["outcome_info"]["predict"])
        person = self.truncate_person(person, self.truncate_length - n_predict)
        person = self.add_predict_tokens_to_person(person)
        return self.flatten_person(person)

    def post_main(self, output, batch=None):
        output["predict_mask"] = output["event"] == self.predict_token_id
        return super().post_main(output, batch)

    def add_predict_tokens_to_person(self, person):
        """Inserts a [PREDICT] event (self.predict_token_id) per prediction, in
        chronological order, so segment ids (event index) follow time"""
        data, predictions = person["data"], person["outcome_info"]["predict"]
        first_abspos = data["abspos"][0][0]
        data["event"].extend([[self.predict_token_id] for _ in predictions])
        data["abspos"].extend([[a] for a in predictions])
        data["age"].extend(
            [[calc_age_from_abspos(first_abspos, a)] for a in predictions]
        )
        person["event_lengths"].extend([1] * len(predictions))

        # Stable sort: a PREDICT token goes after events on the same date
        order = sorted(
            range(len(person["event_lengths"])), key=lambda i: data["abspos"][i][0]
        )
        person["data"] = {key: [seq[i] for i in order] for key, seq in data.items()}
        person["event_lengths"] = [person["event_lengths"][i] for i in order]
        return person

    def _add_outcome_info(self, output: dict, outcome_info: list[dict]) -> dict:
        output["target"] = self._create_targets(outcome_info)
        return super()._add_outcome_info(output, outcome_info)

    def _create_targets(self, outcome_info: list[dict]) -> torch.Tensor:
        """Creates targets (k=prediction window) per predict abspos"""
        targets = []
        for outcome in outcome_info:
            if outcome["outcome"] is None:
                outcome["outcome"] = torch.nan
            predict_abspos = torch.as_tensor(sorted(outcome["predict"]))
            target = (
                predict_abspos.unsqueeze(-1) + self.prediction_windows
            ) >= outcome["outcome"]
            targets.append(target)
        # Left pad so each person's last PREDICT token is in the last slot
        return self.pad(
            targets,
            dtype=torch.float32,
            padding_value=-100,
            padding_side="left",
        )


class AutoregressiveCensorCollate(CensorCollate, AutoregressiveCollate):
    """Autoregressive collate with censoring"""


class PredictCensorCollate(CensorCollate, PredictCollate):
    """Combines Censor with Predict
    This is the standard finetuning collate
    """


class TargetPredictCensorCollate(PredictCensorCollate):
    """For pre-defined targets"""

    def _create_targets(self, outcome_info):
        return self.pad(
            [torch.tensor(outcome["target"]) for outcome in outcome_info],
            dtype=torch.float32,
            padding_value=-100,
            padding_side="left",
        )
