from django.db import models


class PersonEmbedding(models.Model):
    """Stores ReID embedding for each unique person — shared across all cameras."""
    global_id = models.IntegerField(unique=True)
    embedding = models.BinaryField()  # numpy float32 array stored as bytes
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Embedding for Person {self.global_id}"


class Person(models.Model):
    global_id = models.IntegerField(unique=True)
    first_seen = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Person {self.global_id}"


class Visit(models.Model):
    CAM_TYPE_CHOICES = [
        ('entry', 'Entry'),
        ('zone',  'Zone'),
        ('exit',  'Exit'),
    ]
    person           = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='visits')
    cam_label        = models.CharField(max_length=100)
    cam_type         = models.CharField(max_length=10, choices=CAM_TYPE_CHOICES)
    entry_time       = models.DateTimeField(null=True, blank=True)
    exit_time        = models.DateTimeField(null=True, blank=True)
    duration_seconds = models.FloatField(null=True, blank=True)
    overstay         = models.BooleanField(default=False)

    def __str__(self):
        return f"Visit by Person {self.person.global_id} at {self.cam_label}"


class Alert(models.Model):
    visit      = models.ForeignKey(Visit, on_delete=models.CASCADE, related_name='alerts')
    message    = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    resolved   = models.BooleanField(default=False)

    def __str__(self):
        return f"Alert for Person {self.visit.person.global_id} - {self.created_at}"