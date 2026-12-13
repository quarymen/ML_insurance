from django.db import models


class PredictionRequest(models.Model):
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    input_data = models.JSONField()
    probability = models.FloatField()
    prediction = models.BooleanField()
    model_version = models.CharField(max_length=64)

    class Meta:
        ordering = ["-created_at", "-id"]

    @property
    def probability_percent(self):
        return round(self.probability * 100, 1)
