from django.utils import timezone
from django.db import transaction


# Max allowed time in minutes before flagging as overstay
MAX_ALLOWED_MINUTES = 30


def log_entry(global_id: int, cam_label: str, cam_type: str = 'entry'):
    """
    Called when a person is first seen on an entry camera.
    Creates a Person if not exists, opens a new Visit.
    """
    # Import here to avoid loading Django models before apps are ready
    from .models import Person, Visit

    with transaction.atomic():
        person, created = Person.objects.get_or_create(global_id=global_id)

        # Only create a new visit if there is no open visit (no exit yet)
        open_visit = Visit.objects.filter(
            person=person,
            exit_time=None
        ).first()

        if not open_visit:
            Visit.objects.create(
                person=person,
                cam_label=cam_label,
                cam_type=cam_type,
                entry_time=timezone.now()
            )
            print(f"[ENTRY] Person {global_id} entered at {cam_label}")


def log_exit(global_id: int, cam_label: str):
    """
    Called when a person is seen on an exit camera.
    Closes their open Visit and checks for overstay.
    """
    from .models import Person, Visit, Alert

    try:
        person = Person.objects.get(global_id=global_id)
    except Person.DoesNotExist:
        print(f"[EXIT] Person {global_id} not found in DB — skipping")
        return

    with transaction.atomic():
        open_visit = Visit.objects.filter(
            person=person,
            exit_time=None
        ).first()

        if not open_visit:
            print(f"[EXIT] No open visit found for Person {global_id}")
            return

        exit_time = timezone.now()
        duration = (exit_time - open_visit.entry_time).total_seconds()
        is_overstay = duration > (MAX_ALLOWED_MINUTES * 60)

        open_visit.exit_time = exit_time
        open_visit.duration_seconds = duration
        open_visit.overstay = is_overstay
        open_visit.cam_label = cam_label
        open_visit.save()

        print(f"[EXIT] Person {global_id} — duration: {duration/60:.1f} min")

        if is_overstay:
            Alert.objects.create(
                visit=open_visit,
                message=(
                    f"Person {global_id} overstayed by "
                    f"{(duration/60 - MAX_ALLOWED_MINUTES):.1f} minutes."
                )
            )
            print(f"[ALERT] Person {global_id} overstayed!")


def get_active_count() -> int:
    """Returns number of people currently inside (open visits)."""
    from .models import Visit
    return Visit.objects.filter(exit_time=None).count()


def get_recent_alerts(limit: int = 20):
    """Returns most recent unresolved alerts."""
    from .models import Alert
    return Alert.objects.filter(resolved=False).order_by('-created_at')[:limit]