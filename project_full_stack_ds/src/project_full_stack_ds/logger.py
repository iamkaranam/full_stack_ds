import logging

def get_logging(name = __name__,log_path=None,save_logs_to_file = False,log_level = 'INFO',console_log = True):
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        )

    if console_log:
        #for console logging
        console_handler = logging.StreamHandler()
        
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    

    #for file logging
    if log_path and save_logs_to_file:
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger

