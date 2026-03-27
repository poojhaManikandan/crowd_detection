from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('api/visits/', views.api_visits, name='api_visits'),
    path('api/active/', views.api_active_count, name='api_active_count'),
    path('api/alerts/', views.api_alerts, name='api_alerts'),
    path('api/camera/start/', views.start_camera, name='start_camera'),
    path('api/alerts/<int:alert_id>/resolve/', views.resolve_alert, name='resolve_alert'),
]   