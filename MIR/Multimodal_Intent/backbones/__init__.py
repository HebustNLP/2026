from .SubNets.FeatureNets import BERTEncoder
from .FusionNets.MULT import MULT
from .FusionNets.MAG_BERT import MAG_BERT
from .FusionNets.MISA import MISA
from .FusionNets.MMIM import MMIM
from .FusionNets.TCL_MAP import TCL_MAP
from .FusionNets.SDIF_DA import SDIF_DA
from .FusionNets.MIntOOD import MIntOOD
from .FusionNets.MVCL_DAF import MVCL_DAF

text_backbones_map = {
                    'bert-base-uncased': BERTEncoder
                }

methods_map = {
    'mult': MULT,
    'mag_bert': MAG_BERT,
    'misa': MISA,
    'mmim':MMIM,
    'tcl_map': TCL_MAP,
    'sdif_da': SDIF_DA,
    'mintood': MIntOOD,
    'mvcl_daf': MVCL_DAF,
}