from django.http import JsonResponse
from django.shortcuts import render
from .forms import InsuranceForm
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

    return render(request, 'predictor/predict.html', {
        'form': form,
        'result': result
    })

def health_check(request):
    try:
        version = get_service().version
    except ModelUnavailable as exc:
        return JsonResponse({"status": "unavailable", "detail": str(exc)}, status=503)
    return JsonResponse({"status": "ok", "model_version": version})
