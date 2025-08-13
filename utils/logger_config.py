import os 
import logging
import sys


def setup_logger(name=__name__, log_file="logs/apps.log", level=logging.INFO):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(levelname)s -%(message)s')

        # Filehandler 
        filehandler = logging.FileHandler(log_file)
        filehandler.setFormatter(formatter)
        logger.addHandler(filehandler)

        # Consolehandler 

        consolehandler = logging.StreamHandler(sys.stdout)
        consolehandler.setFormatter(formatter)
        logger.addHandler(consolehandler)

        # Avoid duplicate logs 
        logger.propogate = False
    
    return logger