#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Database Integration Module for Al-Deira Educational Platform

This module provides database integration functionality for accessing student records
and performance data from the Django-based Al-Deira platform.

@author: Al-Deira Team
@file: database_integration.py
"""

import os
import sys
from pathlib import Path
import pandas as pd
from typing import Optional, Dict, Any, List

try:
    import django
    from django.conf import settings
    from django.db import connection
    HAS_DJANGO = True
except ImportError:
    HAS_DJANGO = False
    print("Warning: Django not available. Database integration disabled.")


def configure_django():
    """Configure Django settings for the Al-Deira platform integration."""
    if not settings.configured:
        # CRITICAL FIX: The Django project root is at the same level as Al-Deira-Algorithm
        # From Al-Deira-Algorithm/modules/module4_actual_performance/database_integration.py, go up 4 levels
        django_project_root = Path(__file__).parent.parent.parent.parent
        
        # The Django project itself is at this root level, not in a causal_ai_platform subdirectory
        if (django_project_root / 'manage.py').exists():
            # Add the Django project to Python path
            sys.path.insert(0, str(django_project_root))
            os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'causal_ai_platform.settings.development')
            
            try:
                django.setup()
                print(f"✅ Django configured successfully from project root: {django_project_root}")
                return True
            except Exception as e:
                print(f"⚠️ Django setup failed: {e}")
                return False
        else:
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
                        print(f"✅ Django configured from alternative path: {alt_path}")
                        return True
                    except Exception as e:
                        print(f"⚠️ Failed to configure Django from {alt_path}: {e}")
                        continue
            
            print(f"⚠️ Django project (manage.py) not found at expected path: {django_project_root}")
            return False
    return True


class StudentDataRetriever:
    """
    Retrieves student data from the Al-Deira platform database.
    
    This class handles database queries to fetch student records and performance data
    with proper field mappings and error handling.
    """
    
    def __init__(self):
        self.django_available = HAS_DJANGO and configure_django()
        self.StudentRecord = None
        self.User = None
        self.School = None
        
        if self.django_available:
            try:
                from authentication.models import StudentRecord, User, School
                self.StudentRecord = StudentRecord
                self.User = User  
                self.School = School
                print("✅ Models imported successfully")
            except ImportError as e:
                print(f"⚠️ Could not import Django models: {e}")
                self.django_available = False
    
    def get_student_data(self, student_id: str, school: str) -> Optional[pd.DataFrame]:
        """
        Retrieve student data for a specific student and school.
        
        Args:
            student_id (str): The student ID to retrieve data for
            school (str): The school name or identifier
            
        Returns:
            Optional[pd.DataFrame]: Student data as DataFrame or None if not found
        """
        if not self.django_available or not self.StudentRecord:
            print("⚠️ Database integration not available, falling back to CSV")
            return None
        
        try:
            # CRITICAL FIX: Use user__school instead of direct school reference
            # This resolves the "Cannot resolve keyword 'school' into field" error
            student_record = self.StudentRecord.objects.filter(
                student_id=student_id,
                user__school=school  # FIXED: Was 'school=school'
            ).first()
            
            if not student_record:
                print(f"⚠️ No student record found for ID {student_id} in school {school}")
                return None
            
            # Convert student record to dictionary
            student_data = {
                'student_id': student_record.student_id,
                'name': student_record.name,
                'surname': student_record.surname,
                'class_level': student_record.class_level,  # FIXED: Using class_level field
                'school': student_record.user.school.name if student_record.user and student_record.user.school else school,
                'created_at': student_record.created_at,
                'updated_at': student_record.updated_at,
            }
            
            # Add any additional fields from the model
            for field in student_record._meta.fields:
                field_name = field.name
                if field_name not in student_data:
                    try:
                        student_data[field_name] = getattr(student_record, field_name)
                    except AttributeError:
                        pass
            
            # Convert to DataFrame
            df = pd.DataFrame([student_data])
            print(f"✅ Retrieved student data for {student_id}")
            return df
            
        except Exception as e:
            print(f"❌ Database query failed: {e}")
            return None
    
    def get_cohort_data(self, grade_level: str, school: str) -> Optional[pd.DataFrame]:
        """
        Retrieve cohort data for all students in a specific grade and school.
        
        Args:
            grade_level (str): The grade level to retrieve data for
            school (str): The school name or identifier
            
        Returns:
            Optional[pd.DataFrame]: Cohort data as DataFrame or None if not found
        """
        if not self.django_available or not self.StudentRecord:
            print("⚠️ Database integration not available, falling back to CSV")
            return None
        
        try:
            # CRITICAL FIX: Use class_level and user__school fields
            # Get all student records for the grade level
            student_records = self.StudentRecord.objects.filter(
                class_level=grade_level,  # FIXED: Was 'grade_level=grade_level' 
                user__school=school       # FIXED: Was 'school=school'
            )
            
            if not student_records.exists():
                print(f"⚠️ No student records found for grade {grade_level} in school {school}")
                return None
            
            # Convert to list of dictionaries
            cohort_data = []
            for record in student_records:
                student_data = {
                    'student_id': record.student_id,
                    'name': record.name,
                    'surname': record.surname,
                    'class_level': record.class_level,
                    'school': record.user.school.name if record.user and record.user.school else school,
                    'created_at': record.created_at,
                    'updated_at': record.updated_at,
                }
                
                # Add additional fields
                for field in record._meta.fields:
                    field_name = field.name
                    if field_name not in student_data:
                        try:
                            student_data[field_name] = getattr(record, field_name)
                        except AttributeError:
                            pass
                
                cohort_data.append(student_data)
            
            # Convert to DataFrame
            df = pd.DataFrame(cohort_data)
            print(f"✅ Retrieved cohort data: {len(df)} students from grade {grade_level}")
            return df
            
        except Exception as e:
            print(f"❌ Cohort query failed: {e}")
            return None
    
    def test_connection(self) -> bool:
        """
        Test the database connection.
        
        Returns:
            bool: True if connection is successful, False otherwise
        """
        if not self.django_available:
            return False
        
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                result = cursor.fetchone()
                print("✅ Database connection test successful")
                return result[0] == 1
        except Exception as e:
            print(f"❌ Database connection test failed: {e}")
            return False


def get_student_data_with_fallback(student_id: str, school: str, csv_fallback_path: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Get student data with automatic fallback to CSV if database is unavailable.
    
    Args:
        student_id (str): Student ID to retrieve
        school (str): School identifier
        csv_fallback_path (Optional[str]): Path to CSV file for fallback
        
    Returns:
        Optional[pd.DataFrame]: Student data or None if not found
    """
    # Try database first
    retriever = StudentDataRetriever()
    data = retriever.get_student_data(student_id, school)
    
    if data is not None:
        return data
    
    # Fallback to CSV if provided
    if csv_fallback_path and Path(csv_fallback_path).exists():
        print(f"📁 Using CSV fallback: {csv_fallback_path}")
        try:
            df = pd.read_csv(csv_fallback_path)
            # Filter for the specific student
            student_data = df[df['student_id'].astype(str) == str(student_id)]
            if not student_data.empty:
                print(f"✅ Found student {student_id} in CSV fallback")
                return student_data
        except Exception as e:
            print(f"❌ CSV fallback failed: {e}")
    
    print(f"❌ Could not retrieve data for student {student_id}")
    return None


if __name__ == "__main__":
    # Test the database integration
    print("Testing Al-Deira Database Integration...")
    
    retriever = StudentDataRetriever()
    
    # Test connection
    if retriever.test_connection():
        print("✅ Database integration is working")
        
        # Example usage
        # student_data = retriever.get_student_data("100001", "KBZA")
        # cohort_data = retriever.get_cohort_data("Grade_8", "KBZA")
        
    else:
        print("⚠️ Database integration failed - will use CSV fallback")