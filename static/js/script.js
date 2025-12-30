// IPL 2026 Predictor - Main JavaScript

// Form submission handler
document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const team1 = document.getElementById('team1').value;
    const team2 = document.getElementById('team2').value;
    const venue = document.getElementById('venue').value;
    
    // Validation
    if (team1 === team2) {
        alert('❌ Please select different teams!');
        return;
    }
    
    if (!team1 || !team2 || !venue) {
        alert('❌ Please fill all fields!');
        return;
    }
    
    const formData = {
        team1: team1,
        team2: team2,
        venue: venue
    };
    
    // Show loading state
    const submitBtn = this.querySelector('button[type="submit"]');
    const originalText = submitBtn.innerHTML;
    submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Predicting...';
    submitBtn.disabled = true;
    
    try {
        const response = await fetch('/predict-match', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data, team1, team2);
        } else {
            alert('❌ Error: ' + data.error);
        }
    } catch (error) {
        alert('❌ An error occurred. Please try again.');
        console.error(error);
    } finally {
        submitBtn.innerHTML = originalText;
        submitBtn.disabled = false;
    }
});

function displayResults(data, team1, team2) {
    // Show results section
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.style.display = 'block';
    
    // Smooth scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    
    // Update team names
    document.getElementById('result-team1').textContent = team1;
    document.getElementById('result-team2').textContent = team2;
    
    // Update probabilities with animation
    animateCircularProgress('team1-circle', data.team1_prob, '#6A1B9A');
    animateCircularProgress('team2-circle', data.team2_prob, '#DC3545');
    
    document.getElementById('team1-prob-text').textContent = data.team1_prob + '%';
    document.getElementById('team2-prob-text').textContent = data.team2_prob + '%';
    
    // Update scores
    document.getElementById('team1-score').textContent = data.team1_score;
    document.getElementById('team2-score').textContent = data.team2_score;
    
    // Update winner
    document.getElementById('predicted-winner').textContent = data.winner;
    
    // Display key factors comparison
    displayKeyFactors(data.key_factors, team1, team2);
}

function animateCircularProgress(elementId, percentage, color) {
    const element = document.getElementById(elementId);
    const degrees = (percentage / 100) * 360;
    
    // Reset
    element.style.background = `conic-gradient(${color} 0deg, #e9ecef 0deg)`;
    
    // Animate
    setTimeout(() => {
        element.style.transition = 'background 1.5s ease-out';
        element.style.background = `conic-gradient(${color} ${degrees}deg, #e9ecef ${degrees}deg)`;
    }, 100);
}

function displayKeyFactors(factors, team1, team2) {
    const container = document.getElementById('keyFactors');
    container.innerHTML = '';
    
    factors.forEach((factor, index) => {
        const factorDiv = document.createElement('div');
        factorDiv.className = 'factor-comparison';
        factorDiv.style.animationDelay = `${index * 0.1}s`;
        
        const team1Better = factor.team1_value > factor.team2_value;
        
        factorDiv.innerHTML = `
            <h6><i class="fas fa-chart-line"></i> ${factor.factor}</h6>
            <div class="comparison-row">
                <div class="team-value ${team1Better ? 'bg-success text-white' : ''}">
                    ${team1}: ${factor.team1_value}
                </div>
                <div class="mx-3">
                    ${team1Better ? 
                        '<i class="fas fa-arrow-left text-success"></i>' : 
                        '<i class="fas fa-arrow-right text-danger"></i>'}
                </div>
                <div class="team-value ${!team1Better ? 'bg-danger text-white' : ''}">
                    ${team2}: ${factor.team2_value}
                </div>
            </div>
        `;
        
        container.appendChild(factorDiv);
    });
}

// Add animation styles dynamically
const style = document.createElement('style');
style.textContent = `
    .factor-comparison {
        animation: slideIn 0.5s ease-out forwards;
        opacity: 0;
    }
`;
document.head.appendChild(style);