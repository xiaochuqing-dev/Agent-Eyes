def normalize_name(name: str) -> str:
    # 去除首尾空格，按空白符切分后再合并（压缩中间多余空格），最后转首字母大写
    return " ".join(name.strip().split()).title()
