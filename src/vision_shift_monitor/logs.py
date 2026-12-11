import logging 
import sys
from pathlib import Path 

import structlog

def configure_logging(log_file:str|Path|None=None) -> None:
    shared = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso")
    ]
    structlog.configure(
        processors=shared + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    def formatter(renderer):
        return structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta,renderer],
        )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter(structlog.dev.ConsoleRenderer()))
    handlers = [console]

    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True,exist_ok=True)
        fh = logging.FileHandler(log_file,mode="w")
        fh.setFormatter(formatter(structlog.processors.JSONRenderer()))
        handlers.append(fh)

    root = logging.getLogger()
    root.handlers[:] = handlers
    root.setLevel(logging.INFO)