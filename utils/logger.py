
import logging
import sys
from datetime import datetime

from config import LOG_DIR


def setup_logger(name: str = "MultiDocRAG") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []  # avoid duplicate lines when Streamlit reruns

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    log_file = LOG_DIR / f"rag_{datetime.now():%Y%m%d}.log"
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


logger = setup_logger()
