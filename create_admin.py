"""
Script to create an admin user for the Genetic Disorder Prediction System
Run this script once to create the default admin account
"""

import os
import sys
import django

# Setup Django environment
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault(
    'DJANGO_SETTINGS_MODULE',
    'Cryptojacking_Detection_Using_System_and_Network_Metrics.settings'
)

django.setup()

from admins.models import AdminModel
from django.contrib.auth.hashers import make_password


def create_admin():
    """Create default admin user"""

    try:

        # Delete old admin if exists
        AdminModel.objects.filter(username='admin').delete()

        # Create new admin with hashed password
        admin = AdminModel.objects.create(
            username='admin',
            password=make_password('admin'),
            email='admin@geneticdisorder.com'
        )

        print("\nSUCCESS: Admin created successfully!")
        print("Username: admin")
        print("Password: admin")
        print("Email:", admin.email)

    except Exception as e:
        print("ERROR:", e)


if __name__ == '__main__':
    create_admin()