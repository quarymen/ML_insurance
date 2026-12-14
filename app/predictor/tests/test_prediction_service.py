from pathlib import Path
from tempfile import TemporaryDirectory

from django.test import TestCase
from django.urls import reverse
from predictor.services import get_service


class PredictionServiceTests(TestCase):
    def test_published_model_in_form(self):
        data = dict(Gender="Male", Age=45, Driving_License="1", Region_Code=28.0,
                    Previously_Insured="0", Vehicle_Age="1-2 Year", Vehicle_Damage="Yes",
                    Annual_Premium=30000.0, Policy_Sales_Channel=152.0, Vintage=150)
        first = self.client.post(reverse("predict"), data)
        second = self.client.post(reverse("predict"), dict(data, Previously_Insured="1",
                                                          Vehicle_Damage="No"))
        self.assertEqual(first.status_code, 200)
        result = first.context["result"]
        self.assertNotEqual(result["probability"], second.context["result"]["probability"])
        self.assertEqual(result["prediction"], int(result["probability"] >= 0.2477957010269165))
        self.assertEqual(result["explanation"]["threshold"], 0.2477957010269165)
        self.assertEqual(result["model_version"], "99b7649088334e68808578e383e1e64a")
        self.assertEqual(self.client.get(reverse("health")).json()["model_version"],
                         result["model_version"])

    def test_lfs_pointer_reports_unavailable(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text("version https://git-lfs.github.com/spec/v1\n")
            with self.settings(MODEL_BUNDLE_PATH=path):
                get_service.cache_clear()
                self.addCleanup(get_service.cache_clear)
                self.assertEqual(self.client.get(reverse("health")).status_code, 503)
