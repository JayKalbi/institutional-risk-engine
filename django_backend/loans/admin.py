from django.contrib import admin
from .models import LoanApplication, Document, RiskAssessment, AuditLog

@admin.register(LoanApplication)
class LoanApplicationAdmin(admin.ModelAdmin):
    list_display = ('id', 'applicant_name', 'loan_amount', 'submitted_by', 'created_at')
    list_filter = ('created_at', 'submitted_by')
    search_fields = ('applicant_name',)

@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ('id', 'loan_application', 'document_type', 'uploaded_at')
    list_filter = ('document_type', 'uploaded_at')

@admin.register(RiskAssessment)
class RiskAssessmentAdmin(admin.ModelAdmin):
    list_display = ('id', 'loan_application', 'probability_of_default', 'grade', 'decision', 'needs_manual_review')
    list_filter = ('decision', 'grade', 'needs_manual_review')
    search_fields = ('loan_application__applicant_name',)

@admin.register(AuditLog)
class AuditLogAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'action', 'timestamp')
    list_filter = ('action', 'timestamp', 'user')
    search_fields = ('action', 'details')
