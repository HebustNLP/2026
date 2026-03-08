

import os

folder_path = '/home/sharing/disk3/zhangxiaohan/BoneFractureDataset/rotated3'

image_paths = [os.path.join(folder_path, p) for p in os.listdir(folder_path)]


def clean_generation(response):
    """
    for some reason, the open-flamingo based model slightly changes the input prompt (e.g. prepends <unk>, an adds some spaces)
    """
    return response.replace('<unk> ', '').strip()

