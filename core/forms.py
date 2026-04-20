from django import forms

class CropPredictionForm(forms.Form):
    n = forms.FloatField(label='Nitrogen (N)', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 90'}))
    p = forms.FloatField(label='Phosphorus (P)', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 42'}))
    k = forms.FloatField(label='Potassium (K)', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 43'}))
    temperature = forms.FloatField(label='Temperature (°C)', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 24'}))
    humidity = forms.FloatField(label='Humidity (%)', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 80'}))
    ph = forms.FloatField(label='Soil pH', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 6.5'}))
    rainfall = forms.FloatField(label='Rainfall (mm)', widget=forms.NumberInput(attrs={'placeholder': 'e.g. 200'}))
