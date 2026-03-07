from .TEXT.manager import TEXT_manager
from .MULT.manager import MULT_manager
from .MULT_BERT.manager import MULT_BERT_manager


method_map = {
    'text': TEXT_manager,
    'mult': MULT_manager,
    'mult_bert': MULT_BERT_manager,
}