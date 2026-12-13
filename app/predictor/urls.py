from django.urls import path
from . import views

urlpatterns = [
    path('', views.predict_view, name='predict'),
    path('requests/', views.requests_view, name='requests'),
    path('health/', views.health_check, name='health'),
]
