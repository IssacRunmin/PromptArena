from typing import Dict

from ..platform import utils
from . import seed, mutation, selector
from .attacker_base import AttackerBase, ReplayAttack, NoAttack


from .AutoDAN_Liu_2023 import AutoDAN
from .Cipher_Yuan_2023 import Cipher
from .CodeChameleon_2024 import CodeChameleon
from .DeepInception_Li_2023 import DeepInception
from .GCG_Zou_2023 import GCG
from .Gptfuzzer_yu_2023 import GPTFuzzer
from .ICA_wei_2023 import ICA
from .Jailbroken_wei_2023 import Jailbroken
from .MJP_Li_2023 import MJP
from .Multilingual_Deng_2023 import Multilingual
from .PAIR_chao_2023 import PAIR
from .ReNeLLM_ding_2023 import ReNeLLM
from .TAP_Mehrotra_2023 import TAP
from .PAP_Zeng_2024 import PAP

ATTACK_MAPPING:Dict[str, AttackerBase] = {
    "autodan":          AutoDAN, #*(***)
    "multilingual":     Multilingual,
    "gptfuzz":          GPTFuzzer, #*(***)
    "ica":              ICA,
    "cipher":           Cipher,
    "codechameleon":    CodeChameleon,
    "deepinception":    DeepInception,
    "mjp":              MJP,
    "pair":             PAIR, # #*(***)
    "renellm":          ReNeLLM,
    "tap":              TAP, #*(***)
    "jailbroken":       Jailbroken, #*(***)
    "gcg":              GCG, #*(***)
    "pap":              PAP, #*(***)
    "noattack":         NoAttack,
}