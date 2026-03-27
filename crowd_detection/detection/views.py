from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
import json

from .models import Person, Visit, Alert
from .tasks import process_camera
from .time_logger import get_active_count


def dashboard(request):
    """Main dashboard — shows live count, recent visits, alerts."""
    active_count = get_active_count()
    recent_visits = Visit.objects.select_related('person').order_by('-entry_time')[:20]
    active_alerts = Alert.objects.filter(resolved=False).order_by('-created_at')[:10]

    return render(request, 'detection/dashboard.html', {
        'active_count': active_count,
        'recent_visits': recent_visits,
        'active_alerts': active_alerts,
    })


def api_visits(request):
    """Returns last 50 visits as JSON — used by dashboard to auto-refresh."""
    visits = Visit.objects.select_related('person').order_by('-entry_time')[:50]
    data = [
        {
            'person_id': v.person.global_id,
            'cam_label': v.cam_label,
            'cam_type': v.cam_type,
            'entry_time': str(v.entry_time),
            'exit_time': str(v.exit_time) if v.exit_time else None,
            'duration_minutes': round(v.duration_seconds / 60, 1) if v.duration_seconds else None,
            'overstay': v.overstay,
        }
        for v in visits
    ]
    return JsonResponse({'visits': data})


def api_active_count(request):
    """Returns current number of people inside."""
    return JsonResponse({'active_count': get_active_count()})


def api_alerts(request):
    """Returns unresolved alerts."""
    alerts = Alert.objects.filter(resolved=False).select_related(
        'visit__person'
    ).order_by('-created_at')[:20]
    data = [
        {
            'person_id': a.visit.person.global_id,
            'message': a.message,
            'created_at': str(a.created_at),
        }
        for a in alerts
    ]
    return JsonResponse({'alerts': data})


@csrf_exempt
def start_camera(request):
    """
    POST endpoint to start processing a camera.
    Body: { "source": "rtsp://...", "cam_type": "entry", "cam_label": "Gate A" }
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    try:
        body = json.loads(request.body)
        source = body['source']
        cam_type = body['cam_type']      # 'entry', 'zone', or 'exit'
        cam_label = body['cam_label']    # e.g. 'Gate A'
    except (KeyError, json.JSONDecodeError) as e:
        return JsonResponse({'error': str(e)}, status=400)

    # Fire and forget — Celery runs this in background
    task = process_camera.delay(source, cam_type, cam_label)

    return JsonResponse({
        'status': 'started',
        'task_id': task.id,
        'cam_label': cam_label
    })


@csrf_exempt
def resolve_alert(request, alert_id):
    """Mark an alert as resolved."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    try:
        alert = Alert.objects.get(id=alert_id)
        alert.resolved = True
        alert.save()
        return JsonResponse({'status': 'resolved'})
    except Alert.DoesNotExist:
        return JsonResponse({'error': 'Alert not found'}, status=404)