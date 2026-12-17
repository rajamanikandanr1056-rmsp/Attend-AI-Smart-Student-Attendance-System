import sys
import os
import getpass
from werkzeug.security import generate_password_hash

# Ensure database path resolves correctly
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from database.db_manager import DatabaseManager

def create_admin_interactive():
    print("=" * 60)
    print("   MULTIMODAL AI ATTENDANCE SYSTEM - ADMIN INITIALIZATION")
    print("=" * 60)

    db = DatabaseManager()
    db.init_db()

    username = input("\nEnter Admin Username (default: admin): ").strip()
    if not username:
        username = "admin"

    existing_user = db.get_user_by_username(username)
    if existing_user:
        print(f"\n[WARNING] User '{username}' already exists (Role: {existing_user['role']}).")
        overwrite = input("Do you want to update password for this admin? (y/n): ").strip().lower()
        if overwrite != 'y':
            print("Operation canceled.")
            return

    password = getpass.getpass("Enter Admin Password: ").strip()
    confirm_password = getpass.getpass("Confirm Admin Password: ").strip()

    if not password:
        print("❌ Error: Password cannot be empty.")
        return

    if password != confirm_password:
        print("❌ Error: Passwords do not match.")
        return

    password_hash = generate_password_hash(password)

    if existing_user:
        db.update_user_password(existing_user['id'], password_hash)
        print(f"\n✅ Admin password updated successfully for '{username}'!")
    else:
        success, msg = db.create_user(
            username=username,
            password_hash=password_hash,
            role="ADMIN",
            student_id=None,
            department_id=None,
            is_active=1
        )
        if success:
            print(f"\n✅ Admin account '{username}' created successfully!")
            db.log_audit_action(None, username, "CREATE_ADMIN", f"Admin user '{username}' initialized")
        else:
            print(f"\n❌ Error creating admin account: {msg}")

if __name__ == "__main__":
    create_admin_interactive()

