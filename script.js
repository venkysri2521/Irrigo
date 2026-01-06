// GLOBAL STATE
let climateChart = null;
const API_BASE = 'http://127.0.0.1:5000';

// DOM ELEMENTS
const elements = {
    climateStrategy: document.getElementById('climateStrategy'),
    irrigationPlan: document.getElementById('irrigationPlan'),
    priority: document.getElementById('priority'),
    confidence: document.getElementById('confidence'),
    liveTemp: document.getElementById('liveTemp'),
    humidity: document.getElementById('humidity'),
    rainfall: document.getElementById('rainfall'),
    soilMoistureDisplay: document.getElementById('soilMoistureDisplay'),
    season: document.getElementById('season'),
    recommendedCrop: document.getElementById('recommendedCrop'),
    cropConfidence: document.getElementById('cropConfidence'),
    npk: document.getElementById('npk'),
    cropAction: document.getElementById('cropAction'),
    irrigationAction: document.getElementById('irrigationAction'),
    timeAdvice: document.getElementById('timeAdvice'),
    cropStatus: document.getElementById('cropStatus'),
    climateStatus: document.getElementById('climateStatus'),
    weatherStatus: document.getElementById('weatherStatus'),
    lastUpdate: document.getElementById('lastUpdate'),
    soilValue: document.getElementById('soilValue')
};

// INIT
document.addEventListener('DOMContentLoaded', function() {
    document.getElementById('soilMoisture').addEventListener('input', function(e) {
        document.getElementById('soilValue').textContent = e.target.value + '%';
        document.getElementById('soilMoistureDisplay').textContent = e.target.value + '%';
    });
    
    loadAllData();
    setInterval(loadAllData, 30000); // Auto-refresh every 30s
});

// MAIN DATA LOADER
async function loadAllData() {
    const location = document.getElementById('locationSelect').value;
    const soilMoisture = document.getElementById('soilMoisture').value;
    
    try {
        console.log(`📡 Fetching ${location} data...`);
        
        // Get climate data
        const response = await fetch(`/climate/${location}`);
        const data = await response.json();
        
        updateDashboard(data);
        updateCharts(data);
        updateStatus(data);
        
        document.getElementById('lastUpdate').textContent = 
            new Date().toLocaleTimeString();
            
    } catch (error) {
        console.error('❌ API Error:', error);
        showError('Connection failed - Check server.py');
    }
}

function updateDashboard(data) {
    // Climate Strategy
    elements.climateStrategy.textContent = data.climate_strategy || 'Loading...';
    elements.irrigationPlan.textContent = data.irrigation_plan || 'Loading...';
    elements.priority.textContent = data.priority || 'MEDIUM';
    elements.priority.className = `metric-priority metric-priority-${data.priority?.toLowerCase()}`;
    elements.confidence.textContent = Math.round((data.confidence || 0) * 100) + '%';
    
    // Weather
    elements.liveTemp.textContent = data.live_temperature?.toFixed(1) || '--';
    elements.humidity.textContent = data.humidity?.toFixed(0) + '%' || '--';
    elements.rainfall.textContent = data.rainfall?.toFixed(0) + 'mm' || '--';
    elements.soilMoistureDisplay.textContent = data.soil_moisture?.toFixed(0) + '%' || '--';
    elements.season.textContent = data.season?.toUpperCase() || '--';
    
    // Crop
    elements.recommendedCrop.textContent = data.recommended_crop || 'muskmelon';
    elements.cropConfidence.textContent = Math.round((data.confidence || 0) * 100) + '%';
    elements.npk.textContent = `N${data.soil_npk?.N || 60} P${data.soil_npk?.P || 35} K${data.soil_npk?.K || 45}`;
    
    // Actions
    elements.cropAction.textContent = `Plant ${data.recommended_crop || 'recommended crop'}`;
    elements.irrigationAction.textContent = data.irrigation_plan || 'Follow climate plan';
    elements.timeAdvice.textContent = data.time_estimate || 'Optimal time';
    
    // Strategy colors
    const strategy = data.climate_strategy;
    if (strategy?.includes('MONSOON')) {
        elements.climateStrategy.className = 'metric-value strategy-monsoon';
    } else if (strategy?.includes('CRITICAL')) {
        elements.climateStrategy.className = 'metric-value strategy-critical';
    } else {
        elements.climateStrategy.className = 'metric-value strategy-dry';
    }
}

function updateCharts(data) {
    const ctx = document.getElementById('climateChart').getContext('2d');
    
    if (climateChart) climateChart.destroy();
    
    climateChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['MONSOON_HEAVY', 'DRY_SEASON_LIGHT', 'SUMMER_CRITICAL'],
            datasets: [{
                data: [60, 25, 15],
                backgroundColor: ['#10b981', '#f59e0b', '#ef4444'],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    position: 'bottom'
                }
            }
        }
    });
}

function updateStatus(data) {
    elements.cropStatus.textContent = data.crop_model ? '✅' : '❌';
    elements.climateStatus.textContent = data.climate_model ? '✅' : '❌';
    elements.weatherStatus.textContent = data.api_source ? '✅' : '⚠️';
    
    elements.cropStatus.className = data.crop_model ? 'status-ok' : 'status-error';
    elements.climateStatus.className = data.climate_model ? 'status-ok' : 'status-error';
    elements.weatherStatus.className = data.api_source ? 'status-ok' : 'status-warning';
}

function showError(message) {
    elements.climateStrategy.textContent = 'ERROR';
    elements.climateStrategy.className = 'metric-value strategy-critical';
}
