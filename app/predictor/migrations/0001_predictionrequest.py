from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="PredictionRequest",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("created_at", models.DateTimeField(auto_now_add=True, db_index=True)),
                ("input_data", models.JSONField()),
                ("probability", models.FloatField()),
                ("prediction", models.BooleanField()),
                ("model_version", models.CharField(max_length=64)),
            ],
            options={"ordering": ["-created_at", "-id"]},
        ),
    ]
