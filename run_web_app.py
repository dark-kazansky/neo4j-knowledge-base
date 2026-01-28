#!/usr/bin/env python
"""Script to run the Knowledge Base web application."""

import sys
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def main():
    """Run the web application."""
    try:
        from src.knowledge_base.app import run_app
        
        logger.info("Starting Knowledge Base web application...")
        logger.info("Access the application at: http://localhost:5000")
        logger.info("Press Ctrl+C to stop the server")
        
        run_app()
        
    except KeyboardInterrupt:
        logger.info("\nShutting down gracefully...")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed to start application: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
