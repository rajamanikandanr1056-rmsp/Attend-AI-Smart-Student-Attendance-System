import os
import shutil
from pathlib import Path

def remove_readonly(func, path, exc_info):
    import stat
    os.chmod(path, stat.S_IWRITE)
    func(path)

def delete_student_biometrics(student_id, base_dir=None):
    """
    Safely deletes all face images, voice samples, and voice embeddings for a specific student ID.
    Uses pathlib.Path to prevent path traversal attacks and verify boundary constraints.
    Handles missing optional directories gracefully without throwing errors.
    Returns: dict summary of deleted items.
    """
    student_id = str(student_id).strip()
    if not student_id or '/' in student_id or '\\' in student_id or '..' in student_id:
        raise ValueError("Invalid student ID or path traversal attempt detected.")

    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent
    else:
        base_dir = Path(base_dir).resolve()

    data_dir = (base_dir / 'data').resolve()
    
    target_dirs = [
        data_dir / 'students' / student_id,
        data_dir / 'voices' / student_id,
        data_dir / 'voice_embeddings' / student_id
    ]

    deleted_paths = []

    for target_path in target_dirs:
        resolved_path = target_path.resolve()
        
        # Security: Strict boundary check to prevent path traversal
        if not str(resolved_path).startswith(str(data_dir)):
            raise PermissionError(f"Security error: Attempted deletion outside data boundary: {resolved_path}")

        if resolved_path.exists():
            try:
                if resolved_path.is_dir():
                    shutil.rmtree(resolved_path, onerror=remove_readonly)
                else:
                    os.chmod(resolved_path, 0o777)
                    resolved_path.unlink()
                deleted_paths.append(str(resolved_path))
                print(f"[CLEANUP SUCCESS] Removed biometric path: {resolved_path}")
            except Exception as e:
                print(f"[CLEANUP WARNING] Failed to remove {resolved_path}: {e}")

    return {
        "student_id": student_id,
        "deleted_folders": deleted_paths
    }

