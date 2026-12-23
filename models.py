from django.db import models
from django.contrib.auth.hashers import make_password

# Create your models here.
class UserRegistrationModel(models.Model):
    name = models.CharField(max_length=50)
    loginid = models.CharField(max_length=20, unique=True)
    password = models.CharField(max_length=100)
    mobile = models.CharField(max_length=10)
    email = models.EmailField(unique=True)
    locality = models.CharField(max_length=100)
    address = models.CharField(max_length=200)
    city = models.CharField(max_length=50)
    state = models.CharField(max_length=50)
    status = models.CharField(max_length=20, default="waiting")

    def save(self, *args, **kwargs):
        # Hash password before saving if it's not already hashed
        if not self.password.startswith('pbkdf2_'):
            self.password = make_password(self.password)
        super().save(*args, **kwargs)

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = 'UserRegistrations'

class ModelPerformanceModel(models.Model):
    model_name = models.CharField(max_length=100)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'ModelPerformance'

class PredictionHistoryModel(models.Model):
    user = models.ForeignKey(UserRegistrationModel, on_delete=models.CASCADE, null=True)
    cpu_user = models.FloatField()
    cpu_system = models.FloatField()
    cpu_idle = models.FloatField()
    mem_used = models.FloatField()
    mem_percent = models.FloatField()
    network_rx = models.FloatField()
    network_tx = models.FloatField()
    processcount_running = models.FloatField()
    result = models.CharField(max_length=50)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'PredictionHistory'

class AlertModel(models.Model):
    user = models.ForeignKey(UserRegistrationModel, on_delete=models.CASCADE, null=True)
    alert_type = models.CharField(max_length=100)
    message = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'Alerts'

class BlockchainLogModel(models.Model):
    block_index = models.IntegerField(primary_key=True)
    timestamp = models.DateTimeField(auto_now_add=True)
    data = models.TextField()
    previous_hash = models.CharField(max_length=64)
    hash = models.CharField(max_length=64)

    class Meta:
        db_table = 'BlockchainLogs'