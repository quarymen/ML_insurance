from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("predictor", "0001_predictionrequest")]

    operations = [
        migrations.AddField(
            model_name="predictionrequest",
            name="explanation",
            field=models.JSONField(blank=True, null=True),
        ),
    ]
