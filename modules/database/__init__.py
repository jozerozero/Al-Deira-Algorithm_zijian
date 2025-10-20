#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Database Integration Package for Al-Deira Educational Platform

This package provides database connectivity and integration functionality
for the Al-Deira algorithm modules.
"""

from .django_integration import (
    configure_django,
    get_django_models,
    test_django_connection,
    django_integration,
    get_integration_status,
    DjangoIntegrationManager
)

__all__ = [
    'configure_django',
    'get_django_models', 
    'test_django_connection',
    'django_integration',
    'get_integration_status',
    'DjangoIntegrationManager'
]