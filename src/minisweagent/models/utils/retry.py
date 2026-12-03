"""Retry utility for model queries."""

import logging
import os

from tenacity import Retrying, before_sleep_log, retry_if_not_exception_type, stop_after_attempt, wait_exponential


def retry(*, logger: logging.Logger, abort_exceptions: list[type[Exception]]) -> Retrying:
    """Thin wrapper around tenacity.Retrying to make use of global config etc.

    Args:
        logger: Logger to use for reporting retries
        abort_exceptions: Exceptions to abort on.

    Returns:
        A tenacity.Retrying object.
    """
    return Retrying(
        # 当重试次数耗尽后，直接重新抛出最后一次请求产生的原始异常。
        reraise=True,
        # 用于限制最大尝试次数，默认值为 10
        stop=stop_after_attempt(int(os.getenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "10"))),
        # Exponential Backoff（指数退避） 策略。
        wait=wait_exponential(multiplier=1, min=4, max=60),
        # 重试前的回调
        before_sleep=before_sleep_log(logger, logging.WARNING),
        # 如果抛出的异常不属于指定的异常类型及其子类，则允许重试。
        retry=retry_if_not_exception_type(tuple(abort_exceptions)),
    )
