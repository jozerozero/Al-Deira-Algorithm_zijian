#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Django Integration Module for Al-Deira Educational Platform

This module provides the core Django integration functionality for the Al-Deira
algorithm modules to connect with the main educational platform.

@author: Al-Deira Team
@file: django_integration.py
"""

import os
import sys
from pathlib import Path
import logging

try:
    import django
    from django.conf import settings
    from django.apps import apps
    from django.db import connection
    HAS_DJANGO = True
except ImportError:
    HAS_DJANGO = False
    django = None
    settings = None
    apps = None
    connection = None

# Set up logging
logger = logging.getLogger(__name__)


def configure_django():
    """Configure Django settings for the Al-Deira platform integration."""
    if not HAS_DJANGO:
        logger.warning("Django is not available. Platform integration disabled.")
        return False
        
    if not settings.configured:
        # CRITICAL FIX: The Django project root is at the same level as Al-Deira-Algorithm
        # From Al-Deira-Algorithm/modules/database/django_integration.py, go up 4 levels
        django_project_root = Path(__file__).parent.parent.parent.parent
        
        # The Django project itself is at this root level, not in a causal_ai_platform subdirectory
        if (django_project_root / 'manage.py').exists():
            # Add the Django project to Python path
            sys.path.insert(0, str(django_project_root))
            
            # Set Django settings module
            os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'causal_ai_platform.settings.development')
            
            try:
                # Initialize Django
                django.setup()
                logger.info(f"✅ Django configured successfully from project root: {django_project_root}")
                return True
            except Exception as e:
                logger.error(f"❌ Django setup failed: {e}")
                return False
        else:
            logger.error(f"❌ Django project (manage.py) not found at expected path: {django_project_root}")
            
            # Try alternative paths as fallback
            alternative_paths = [
                Path(__file__).parent.parent.parent,  # Go up 3 levels
                Path(__file__).parent.parent.parent.parent.parent,  # Go up 5 levels
                Path.cwd(),  # Current working directory
                Path(__file__).parent.parent.parent.parent / 'causal_ai_platform',  # Old path for compatibility
            ]
            
            for alt_path in alternative_paths:
                if (alt_path / 'manage.py').exists() or (alt_path / 'causal_ai_platform').exists():
                    sys.path.insert(0, str(alt_path))
                    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'causal_ai_platform.settings.development')
                    try:
                        django.setup()
                        logger.info(f"✅ Django configured from alternative path: {alt_path}")
                        return True
                    except Exception as e:
                        logger.warning(f"Failed to configure Django from {alt_path}: {e}")
                        continue
            
            logger.error("❌ Could not find Django project in any expected location")
            return False
    
    logger.info("✅ Django already configured")
    return True


def get_django_models():
    """
    Get Django models for the Al-Deira platform.
    
    Returns:
        dict: Dictionary containing model classes or None if Django unavailable
    """
    if not configure_django():
        return None
    
    try:
        # Import models from the authentication app
        from authentication.models import (
            CustomUser, School, StudentRecord, CausalGraph
        )
        
        models = {
            'CustomUser': CustomUser,
            'School': School,
            'StudentRecord': StudentRecord,
            'CausalGraph': CausalGraph,
        }
        
        logger.info("✅ Django models imported successfully")
        return models
        
    except ImportError as e:
        logger.error(f"❌ Failed to import Django models: {e}")
        return None


def test_django_connection():
    """
    Test the Django database connection.
    
    Returns:
        bool: True if connection successful, False otherwise
    """
    if not configure_django():
        return False
    
    try:
        # Test database connection
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            result = cursor.fetchone()
            
        if result and result[0] == 1:
            logger.info("✅ Django database connection test successful")
            return True
        else:
            logger.error("❌ Django database connection test failed - unexpected result")
            return False
            
    except Exception as e:
        logger.error(f"❌ Django database connection test failed: {e}")
        return False


def get_app_models(app_name: str):
    """
    Get all models from a specific Django app.
    
    Args:
        app_name (str): Name of the Django app
        
    Returns:
        dict: Dictionary of model name to model class
    """
    if not configure_django():
        return {}
    
    try:
        app_config = apps.get_app_config(app_name)
        models = {}
        
        for model in app_config.get_models():
            models[model.__name__] = model
        
        logger.info(f"✅ Retrieved {len(models)} models from app '{app_name}'")
        return models
        
    except Exception as e:
        logger.error(f"❌ Failed to get models from app '{app_name}': {e}")
        return {}


def execute_raw_query(query: str, params: list = None):
    """
    Execute a raw SQL query using Django's database connection.
    
    Args:
        query (str): SQL query to execute
        params (list): Query parameters
        
    Returns:
        list: Query results or None if failed
    """
    if not configure_django():
        return None
    
    try:
        with connection.cursor() as cursor:
            cursor.execute(query, params or [])
            columns = [col[0] for col in cursor.description] if cursor.description else []
            results = cursor.fetchall()
            
            # Convert to list of dictionaries
            result_dicts = []
            for row in results:
                result_dicts.append(dict(zip(columns, row)))
            
            logger.info(f"✅ Executed query successfully, returned {len(result_dicts)} rows")
            return result_dicts
            
    except Exception as e:
        logger.error(f"❌ Raw query execution failed: {e}")
        return None


class DjangoIntegrationManager:
    """
    Manager class for Django integration functionality.
    """
    
    def __init__(self):
        self.configured = configure_django()
        self.models = get_django_models() if self.configured else {}
    
    def is_available(self) -> bool:
        """Check if Django integration is available."""
        return self.configured and bool(self.models)
    
    def get_model(self, model_name: str):
        """Get a specific model class."""
        return self.models.get(model_name) if self.models else None
    
    def test_connection(self) -> bool:
        """Test the database connection."""
        return test_django_connection()
    
    def refresh_models(self):
        """Refresh the models dictionary."""
        if self.configured:
            self.models = get_django_models()


# Global instance for easy access
django_integration = DjangoIntegrationManager()


def get_integration_status():
    """
    Get the current integration status.
    
    Returns:
        dict: Status information
    """
    status = {
        'django_available': HAS_DJANGO,
        'django_configured': django_integration.configured,
        'models_loaded': bool(django_integration.models),
        'connection_working': False,
    }
    
    if django_integration.configured:
        status['connection_working'] = django_integration.test_connection()
    
    return status


if __name__ == "__main__":
    # Test the Django integration
    print("🧪 Testing Al-Deira Django Integration...")
    
    status = get_integration_status()
    print(f"📊 Integration Status:")
    for key, value in status.items():
        emoji = "✅" if value else "❌"
        print(f"   {emoji} {key}: {value}")
    
    if status['models_loaded']:
        print(f"\n📋 Available Models: {list(django_integration.models.keys())}")
    
    if status['connection_working']:
        print("\n🎉 Django integration is fully operational!")
    else:
        print("\n⚠️ Django integration has issues - check configuration")