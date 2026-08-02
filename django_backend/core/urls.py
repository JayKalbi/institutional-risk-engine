"""
URL configuration for core project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from loans import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.index, name='index'),
    path('api/predict', views.proxy_predict, name='proxy_predict'),
    path('api/narrative', views.proxy_narrative, name='proxy_narrative'),
    path('api/macro_stress', views.proxy_macro_stress, name='proxy_macro_stress'),
    path('api/multi_agent_committee', views.proxy_multi_agent, name='proxy_multi_agent'),
    path('api/verify_documents', views.proxy_verify_documents, name='proxy_verify_documents'),
]
