from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from predictor.models import PredictionRequest


class RequestHistoryTests(TestCase):
    def test_prediction_is_saved_and_shown_in_history(self):
        payload = {
            "Gender": "Male",
            "Age": "43",
            "Driving_License": "1",
            "Region_Code": "28",
            "Previously_Insured": "0",
            "Vehicle_Age": "> 2 Years",
            "Vehicle_Damage": "Yes",
            "Annual_Premium": "58911",
            "Policy_Sales_Channel": "26",
            "Vintage": "288",
        }
        with patch("predictor.views.get_service") as service:
            service.return_value.predict.return_value = {
                "probability": 0.549,
                "prediction": 1,
                "model_version": "test-version",
                "explanation": {
                    "threshold": 0.5,
                    "increased_by": [{"label": "Возраст", "value": "43", "impact": 0.2}],
                    "decreased_by": [],
                },
            }
            response = self.client.post(reverse("predict"), payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(PredictionRequest.objects.count(), 1)
        history = self.client.get(reverse("requests"))
        self.assertContains(history, "54,9%")
        self.assertContains(history, "Мужской")
        self.assertContains(history, "test-version")
        self.assertContains(history, "Почему модель дала такой прогноз")
        self.assertContains(history, "Возраст: 43")

    def test_empty_history(self):
        self.assertContains(self.client.get(reverse("requests")), "Запросов пока нет")
