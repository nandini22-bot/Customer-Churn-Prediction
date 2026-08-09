/* script.js - AJAX handlers and UI updates for churn predictor */

document.addEventListener('DOMContentLoaded', function() {
    const churnForm = document.getElementById('churnForm');
    const predictBtn = document.getElementById('predictBtn');
    
    // Result UI Elements
    const resultPlaceholder = document.getElementById('resultPlaceholder');
    const resultCard = document.getElementById('resultCard');
    const resultTitle = document.getElementById('resultTitle');
    const resultBadge = document.getElementById('resultBadge');
    const probabilityVal = document.getElementById('probabilityVal');
    const probabilityBarInner = document.getElementById('probabilityBarInner');
    const explanationText = document.getElementById('explanationText');
    const modelUsedText = document.getElementById('modelUsedText');
    
    // Error Toast Element
    const errorToast = document.getElementById('errorToast');

    if (churnForm) {
        churnForm.addEventListener('submit', function(event) {
            event.preventDefault();
            
            // Clear previous errors
            errorToast.style.display = 'none';
            errorToast.textContent = '';
            
            // Client-side validations
            const tenure = parseInt(document.getElementById('tenure').value);
            const monthlyCharges = parseFloat(document.getElementById('monthly_charges').value);
            const totalCharges = parseFloat(document.getElementById('total_charges').value);

            if (isNaN(tenure) || tenure < 0) {
                showError("Customer tenure must be a non-negative number.");
                return;
            }

            if (isNaN(monthlyCharges) || monthlyCharges < 0) {
                showError("Monthly charges must be a non-negative number.");
                return;
            }

            if (isNaN(totalCharges) || totalCharges < 0) {
                showError("Total charges must be a non-negative number.");
                return;
            }

            // Disable submit button during request
            predictBtn.disabled = true;
            predictBtn.textContent = 'Calculating Predictors...';

            // Gather Form Data
            const formData = new FormData(churnForm);
            const dataObject = {};
            formData.forEach((value, key) => {
                dataObject[key] = value;
            });

            // Make POST request to Flask Predict endpoint
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(dataObject)
            })
            .then(response => {
                if (!response.ok) {
                    return response.json().then(err => { throw new Error(err.error || "Server responded with an error.") });
                }
                return response.json();
            })
            .then(data => {
                // Hide placeholder
                resultPlaceholder.style.display = 'none';
                
                // Show Result Card
                resultCard.style.display = 'block';
                
                // Reset classes
                resultCard.className = 'result-card'; 
                
                // Populate prediction details
                const probPercent = Math.round(data.churn_probability * 100);
                probabilityVal.textContent = `${probPercent}%`;
                probabilityBarInner.style.width = `${probPercent}%`;
                explanationText.innerHTML = `<strong>Prediction Insight:</strong> ${data.explanation}`;
                modelUsedText.textContent = `Engine: Saved ${data.model_used} model`;

                if (data.prediction === 'Churn') {
                    resultCard.classList.add('churn');
                    resultBadge.textContent = 'High Risk';
                    resultTitle.textContent = '⚠️ Customer is likely to churn';
                } else {
                    resultCard.classList.add('stay');
                    resultBadge.textContent = 'Low Risk';
                    resultTitle.textContent = '✅ Customer is likely to stay';
                }
                
                // Scroll result card into view on small screens
                resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            })
            .catch(error => {
                console.error('Prediction Error:', error);
                showError(error.message || "An unexpected error occurred. Please check details and try again.");
            })
            .finally(() => {
                // Re-enable button
                predictBtn.disabled = false;
                predictBtn.textContent = 'Predict Churn';
            });
        });
    }

    function showError(message) {
        errorToast.textContent = message;
        errorToast.style.display = 'block';
        errorToast.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // Auto-calculate Total Charges approximately based on Monthly Charges * tenure for user assistance
    const tenureInput = document.getElementById('tenure');
    const monthlyInput = document.getElementById('monthly_charges');
    const totalInput = document.getElementById('total_charges');

    if (tenureInput && monthlyInput && totalInput) {
        const autoCalculateTotal = () => {
            const tenureVal = parseInt(tenureInput.value) || 0;
            const monthlyVal = parseFloat(monthlyInput.value) || 0.0;
            if (tenureVal > 0 && monthlyVal > 0) {
                // Only autocomplete if empty or 0 to let users write manually if they prefer
                if (!totalInput.value || parseFloat(totalInput.value) === 0) {
                    totalInput.value = (tenureVal * monthlyVal).toFixed(2);
                }
            }
        };

        tenureInput.addEventListener('change', autoCalculateTotal);
        monthlyInput.addEventListener('change', autoCalculateTotal);
    }
});
