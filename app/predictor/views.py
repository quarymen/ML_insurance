from django.http import JsonResponse
from django.core.paginator import Paginator
from django.shortcuts import render
from .forms import InsuranceForm
from .models import PredictionRequest
from .schema import INPUT_SCHEMA
from .services import ModelUnavailable, get_service


def predict_view(request):
    form = InsuranceForm(request.POST or None)
    result = None

    if request.method == 'POST' and form.is_valid():
        payload = form.cleaned_data
        try:
            result = get_service().predict(payload)
        except ModelUnavailable as exc:
            form.add_error(None, str(exc))
            return render(request, 'predictor/predict.html', {'form': form}, status=503)

        # Добавляем удобный процент для вывода в HTML (0.5 -> 50.0)
        result['probability_percent'] = round(result['probability'] * 100, 1)
        PredictionRequest.objects.create(
            input_data=payload,
            probability=result['probability'],
            prediction=bool(result['prediction']),
            model_version=result['model_version'],
            explanation=result.get('explanation'),
        )

    return render(request, 'predictor/predict.html', {
        'form': form,
        'result': result
    })


def requests_view(request):
    page = Paginator(PredictionRequest.objects.all(), 25).get_page(request.GET.get('page'))
    for entry in page:
        entry.fields_for_display = [
            (
                field['label'],
                {str(value): label for value, label in field.get('choices', [])}.get(
                    str(entry.input_data.get(name)), entry.input_data.get(name)
                ),
            )
            for name, field in INPUT_SCHEMA.items()
        ]
    return render(request, 'predictor/requests.html', {'page': page})

def health_check(request):
    try:
        version = get_service().version
    except ModelUnavailable as exc:
        return JsonResponse({"status": "unavailable", "detail": str(exc)}, status=503)
    return JsonResponse({"status": "ok", "model_version": version})
