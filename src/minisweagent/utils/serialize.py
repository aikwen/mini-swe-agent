from typing import Any

UNSET = object()


def recursive_merge(*dictionaries: dict | None) -> dict:
    """Merge multiple dictionaries recursively.

    Later dictionaries take precedence over earlier ones.
    Nested dictionaries are merged recursively.
    UNSET values are skipped.
    """
    if not dictionaries:
        return {}
    result: dict[str, Any] = {}
    for d in dictionaries:
        # item 本身是 None
        if d is None:
            continue
        # item 
        for key, value in d.items():

            # item 中的 value 是 unset
            # UNSET 是一个 Sentinel Object（哨兵对象），用于区分「没有提供值」与「显式提供了 None」
            if value is UNSET:
                continue

            # 旧值和新值都是字典。
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = recursive_merge(result[key], value)

            # 新值是字典，但旧值不存在或者不是字典。
            elif isinstance(value, dict):
                # Recursively merge dict values to filter out nested UNSET values
                result[key] = recursive_merge(value)

            # 新值不是字典。
            else:
                result[key] = value

    return result
