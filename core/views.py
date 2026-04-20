from django.shortcuts import render
from django.http import JsonResponse
from .forms import CropPredictionForm
from .ml_engine import MLEngine
from .rag_engine import RAGEngine
import logging

# Initialize engines
ml_engine = MLEngine()
rag_engine = None # Lazy load RAG as it's heavy

def get_rag_engine():
    global rag_engine
    if rag_engine is None:
        rag_engine = RAGEngine()
    return rag_engine

def dashboard(request):
    prediction = None
    chat_response = None
    query = ""
    form = CropPredictionForm()

    if request.method == 'POST':
        if 'predict_btn' in request.POST:
            form = CropPredictionForm(request.POST)
            if form.is_valid():
                data = {
                    'N': form.cleaned_data['n'],
                    'P': form.cleaned_data['p'],
                    'K': form.cleaned_data['k'],
                    'temperature': form.cleaned_data['temperature'],
                    'humidity': form.cleaned_data['humidity'],
                    'ph': form.cleaned_data['ph'],
                    'rainfall': form.cleaned_data['rainfall']
                }
                prediction = ml_engine.predict(data)
        
        elif 'chat_btn' in request.POST or 'query' in request.POST:
            query = request.POST.get('query', '')
            if query:
                try:
                    engine = get_rag_engine()
                    chat_response = engine.query(query)
                    
                    # AJAX support
                    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
                        return JsonResponse({'response': chat_response})
                except Exception as e:
                    error_msg = f"⚠️ Advisory System Error: Could not load the local AI model. Please ensure you are connected to the internet for the initial download and try again. (Details: {str(e)})"
                    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
                        return JsonResponse({'error': error_msg}, status=500)
                    chat_response = error_msg

    return render(request, 'dashboard.html', {
        'form': form,
        'prediction': prediction,
        'chat_response': chat_response,
        'query': query
    })

