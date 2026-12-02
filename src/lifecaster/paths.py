"""Controls Paths"""

import getpass
import os
import platform
import random
import shutil
from pathlib import Path

from lifecaster.utils import rprint


class ProjectPaths:
    """
    Class containing file paths for the project directory and its subdirectories.
    """

    def __init__(self, project_folder=None) -> None:
        """
        Initialize the ProjectPaths class with base directory.

        Args:
            project_folder (str): The base directory of the project.
        """
        # Repo root (src/lifecaster/paths.py -> 2 levels up), whatever the folder is named
        self.project_folder = (
            Path(project_folder)
            if project_folder is not None
            else Path(__file__).resolve().parents[2]
        )

        self.DATA = self.project_folder / "data"
        self.CHECKPOINTS = self.project_folder / "checkpoints"
        self.CONFIGS = self.project_folder / "configs"
        self.TABLES = self.project_folder / "tables"
        self.FIGURES = self.project_folder / "figures"
        self.LOGS = self.project_folder / "logs"
        self.TEMP_FILES = self.DATA / "temp_files"
        self.DUMP_DIR = self.DATA / "dumps"


FPATH = ProjectPaths()


def get_wandb_runid(experiment_name: str):
    """Gets a random name for a run id"""
    # Child ranks started by Lightning inherit this from rank 0
    if run_id := os.environ.get("LIFECASTER_RUN_ID"):
        return run_id
    # fmt: off
    adjectives =['abundant', 'accessible', 'accommodating', 'accurate', 'adaptable', 'adept', 'admirable', 'adorable', 'adventurous', 'affable', 'affectionate', 'aggressive', 'agile', 'agreeable', 'agreeing', 'alert', 'alive', 'alluring', 'amazed', 'amazing', 'amiable', 'amused', 'amusing', 'angry', 'annoyed', 'annoying', 'anxious', 'apprehensive', 'arrogant', 'artful', 'artistic', 'ashamed', 'assertive', 'astonishing', 'astute', 'attentive', 'attractive', 'audacious', 'authentic', 'average', 'avid', 'awful', 'bad', 'balanced', 'beautiful', 'benevolent', 'better', 'bewildered', 'black', 'blissful', 'bloody', 'blue', 'blushing', 'bold', 'bored', 'brainy', 'brave', 'breakable', 'bright', 'brilliant', 'bubbly', 'buoyant', 'busy', 'calm', 'capable', 'carefree', 'careful', 'caring', 'cautious', 'centered', 'charismatic', 'charming', 'cheerful', 'chilly', 'classy', 'clean', 'clear', 'clever', 'cloudy', 'clumsy', 'colorful', 'colossal', 'combative', 'comfortable', 'committed', 'compassionate', 'competent', 'concerned', 'condemned', 'confident', 'confused', 'considerate', 'constructive', 'contemplative', 'content', 'convivial', 'cooperative', 'cordial', 'courageous', 'courteous', 'crafty', 'crazy', 'creative', 'credible', 'creepy', 'crowded', 'cruel', 'curious', 'curvy', 'cute', 'dangerous', 'daring', 'dark', 'dashing', 'dead', 'decisive', 'dedicated', 'defeated', 'defiant', 'deliberate', 'delightful', 'dependable', 'depressed', 'desirable', 'determined', 'devoted', 'different', 'difficult', 'dignified', 'diligent', 'diplomatic', 'direct', 'discerning', 'discreet', 'disgusted', 'distinct', 'disturbed', 'dizzy', 'doubtful', 'drab', 'dull', 'dynamic', 'eager', 'earnest', 'easy', 'effective', 'efficient', 'elated', 'elegant', 'eloquent', 'embarrassed', 'empathetic', 'enchanting', 'encouraging', 'energetic', 'engaged', 'enthusiastic', 'envious', 'ethical', 'evil', 'excited', 'exemplary', 'exotic', 'expensive', 'experienced', 'extraordinary', 'exuberant', 'fair', 'faithful', 'famous', 'fancy', 'fantastic', 'fearless', 'fierce', 'fiery', 'filthy', 'fine', 'focused', 'foolish', 'forthright', 'fragile', 'frail', 'frantic', 'friendly', 'frightened', 'funny', 'gentle', 'genuine', 'gifted', 'giving', 'glamorous', 'gleaming', 'glorious', 'good', 'gorgeous', 'graceful', 'gregarious', 'grieving', 'grotesque', 'grumpy', 'handsome', 'happy', 'hardworking', 'harmonious', 'healthy', 'helpful', 'helpless', 'heroic', 'hilarious', 'homeless', 'homely', 'honest', 'hopeful', 'horrible', 'humble', 'humorous', 'hungry', 'hurt', 'ill', 'imaginative', 'impartial', 'important', 'impossible', 'incomparable', 'independent', 'inexpensive', 'ingenious', 'innocent', 'innovative', 'inquisitive', 'inspired', 'inspiring', 'intellectual', 'intelligent', 'intuitive', 'inventive', 'inviting', 'itchy', 'jealous', 'jittery', 'jolly', 'jovial', 'joyful', 'joyous', 'judicious', 'just', 'keen', 'kind', 'knowledgeable', 'laudable', 'lazy', 'leaderly', 'lenient', 'light', 'likable', 'lively', 'logical', 'lonely', 'long', 'lovely', 'loyal', 'lucid', 'lucky', 'magical', 'magnificent', 'majestic', 'mature', 'methodical', 'meticulous', 'mighty', 'mindful', 'misty', 'modern', 'modest', 'motionless', 'motivated', 'muddy', 'mushy', 'mysterious', 'nasty', 'natural', 'naughty', 'nervous', 'nice', 'nifty', 'noble', 'nurturing', 'nutty', 'obedient', 'obnoxious', 'odd', 'open', 'optimistic', 'orderly', 'organized', 'outgoing', 'outrageous', 'outstanding', 'panicky', 'passionate', 'patient', 'peaceful', 'perceptive', 'perfect', 'persistent', 'philosophical', 'plain', 'playful', 'pleasant', 'poised', 'polished', 'poor', 'positive', 'powerful', 'practical', 'precious', 'precise', 'prickly', 'proactive', 'productive', 'proficient', 'proud', 'prudent', 'punctual', 'putrid', 'puzzled', 'quaint', 'quick', 'radiant', 'rational', 'real', 'reliable', 'relieved', 'remarkable', 'repulsive', 'resilient', 'resolute', 'resourceful', 'respectful', 'responsible', 'responsive', 'reverent', 'rich', 'robust', 'savvy', 'scary', 'scholarly', 'selfish', 'selfless', 'sensible', 'serene', 'sharp', 'shiny', 'shrewd', 'shy', 'silly', 'sincere', 'skillful', 'sleepy', 'smart', 'smiling', 'smoggy', 'sociable', 'solid', 'sore', 'sparkling', 'spirited', 'splendid', 'spontaneous', 'spotless', 'steadfast', 'steady', 'stormy', 'strange', 'strategic', 'strong', 'studious', 'stupid', 'successful', 'super', 'supportive', 'sustainable', 'sympathetic', 'tactful', 'talented', 'tame', 'tasty', 'tenacious', 'tender', 'tense', 'terrible', 'thankful', 'thoughtful', 'thoughtless', 'thriving', 'tired', 'tireless', 'tolerant', 'tough', 'troubled', 'trustworthy', 'ugliest', 'ugly', 'unassuming', 'unbiased', 'understanding', 'uninterested', 'unique', 'unsightly', 'unusual', 'upbeat', 'upset', 'uptight', 'vast', 'versatile', 'vibrant', 'victorious', 'vigilant', 'vivacious', 'vivid', 'wandering', 'warm', 'weary', 'wicked', 'wild', 'wise', 'witty', 'worried', 'worrisome', 'wrong', 'youthful', 'zany', 'zealous', 'zestful']
    nouns = ["tiger", "falcon", "whale", "dragon", "phoenix", "eagle", "panther", "lion", "wolf", "hawk", "unicorn", "griffin", "centaur", "hydra", "lynx", "serpent", "kraken", "bear", "cheetah", "orca", "rhino", "cougar", "leopard", "cobra", "jaguar", "raven", "sparrow", "sphinx", "chameleon", "pelican", "giraffe", "fox", "ocelot", "mustang", "buffalo", "stallion", "hippo", "bison", "shark", "gazelle", "otter", "penguin"]
    # fmt: on

    file_dir = FPATH.LOGS / experiment_name

    run_number = 1
    if len(files := list(file_dir.glob("*"))) > 0:
        run_number = max([int(file.stem.split("_")[0]) for file in files])
        run_number += 1
    run_id = f"{run_number:03d}_{random.choice(adjectives)}_{random.choice(nouns)}"
    os.environ["LIFECASTER_RUN_ID"] = run_id

    return run_id
