from django.db import models
from django.contrib.auth.models import User

class LoanApplication(models.Model):
    # Applicant details
    applicant_name = models.CharField(max_length=255)
    age_group = models.CharField(max_length=50, default="35-44")
    sex = models.CharField(max_length=50, default="Male")
    race = models.CharField(max_length=50, default="White")
    
    # Financial metrics
    loan_amount = models.DecimalField(max_digits=12, decimal_places=2)
    income = models.DecimalField(max_digits=12, decimal_places=2)
    property_value = models.DecimalField(max_digits=12, decimal_places=2)
    debt_to_income_ratio = models.DecimalField(max_digits=5, decimal_places=2)
    loan_to_value_ratio = models.DecimalField(max_digits=5, decimal_places=2)
    loan_term = models.IntegerField(default=360) # in months

    # Submission metadata
    submitted_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, related_name="submitted_applications")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"App #{self.id} - {self.applicant_name} (${self.loan_amount})"

class Document(models.Model):
    loan_application = models.ForeignKey(LoanApplication, on_delete=models.CASCADE, related_name="documents")
    file = models.FileField(upload_to="documents/%Y/%m/%d/")
    document_type = models.CharField(max_length=50, choices=[('SOP', 'Business Plan / SOP'), ('W2', 'W-2 Form'), ('TAX', 'Tax Return'), ('OTHER', 'Other')])
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.document_type} for App #{self.loan_application.id}"

class RiskAssessment(models.Model):
    loan_application = models.OneToOneField(LoanApplication, on_delete=models.CASCADE, related_name="assessment")
    
    # Quantitative
    probability_of_default = models.DecimalField(max_digits=5, decimal_places=4, null=True, blank=True)
    loss_given_default = models.DecimalField(max_digits=5, decimal_places=4, null=True, blank=True)
    expected_credit_loss = models.DecimalField(max_digits=12, decimal_places=2, null=True, blank=True)
    grade = models.CharField(max_length=50, null=True, blank=True)
    decision = models.CharField(max_length=50, null=True, blank=True)
    
    # Qualitative (LLM)
    llm_narrative = models.TextField(null=True, blank=True)
    needs_manual_review = models.BooleanField(default=False)
    
    assessed_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Assessment for App #{self.loan_application.id} - {self.decision}"

class AuditLog(models.Model):
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True)
    action = models.CharField(max_length=255)
    details = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user} - {self.action} at {self.timestamp}"
