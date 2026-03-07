from .MAG.manager import MAG_manager
from .MISA.manager import MISA_manager
from .TCL_MAP.manager import TCL_MAP_manager
# 新增MAP_PMDF系列管理器的导入（路径需与实际文件结构一致）
from .MAP_PMDF.manager import MAP_PMDF_manager 
from .MAP_PMDF_wo_MAP.manager import MAP_PMDF_wo_MAP_manager
# 新增MAP_PMDF_wo_PMDF管理器导入（核心修改）
from .MAP_PMDF_wo_PMDF.manager import MAP_PMDF_wo_PMDF_manager

# 方法映射字典：添加所有MAP_PMDF变体的映射
method_map = {
    'mag': MAG_manager,
    'misa': MISA_manager,
    'tcl_map': TCL_MAP_manager,
    'map_pmdf': MAP_PMDF_manager,
    'map_pmdf_wo_map': MAP_PMDF_wo_MAP_manager,
    # 新增map_pmdf_wo_pmdf的映射（核心修改）
    'map_pmdf_wo_pmdf': MAP_PMDF_wo_PMDF_manager,
}