// IPL 2026 Analytics - Chart.js Visualizations

// Fetch analytics data from Flask backend
async function loadAnalyticsData() {
    try {
        const response = await fetch('/api/analytics-data');
        const data = await response.json();
        
        createSquadStrengthChart(data.team_stats);
        createWinRateChart(data.team_stats);
        createAuctionSpendingChart(data.team_stats);
        createBattingBowlingChart(data.team_stats);
        createRadarChart(data.team_stats);
        
    } catch (error) {
        console.error('Error loading analytics:', error);
    }
}

// 1. Squad Strength Bar Chart
function createSquadStrengthChart(teamStats) {
    const ctx = document.getElementById('squadStrengthChart').getContext('2d');
    
    const teams = Object.keys(teamStats);
    const strengths = teams.map(team => teamStats[team].squad_strength);
    
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: teams,
            datasets: [{
                label: 'Squad Strength',
                data: strengths,
                backgroundColor: 'rgba(106, 27, 154, 0.8)',
                borderColor: 'rgba(106, 27, 154, 1)',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { display: false },
                title: {
                    display: true,
                    text: 'Team Squad Strength (Out of 100)',
                    font: { size: 16, weight: 'bold' }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100
                }
            }
        }
    });
}

// 2. Win Rate Pie Chart
function createWinRateChart(teamStats) {
    const ctx = document.getElementById('winRateChart').getContext('2d');
    
    const teams = Object.keys(teamStats);
    const winRates = teams.map(team => teamStats[team].win_rate);
    
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: teams,
            datasets: [{
                label: 'Win Rate (%)',
                data: winRates,
                backgroundColor: [
                    '#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF',
                    '#FF9F40', '#FF6384', '#C9CBCF', '#4BC0C0', '#FF6384'
                ],
                borderWidth: 3,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'right',
                    labels: { padding: 10 }
                },
                title: {
                    display: true,
                    text: 'Win Rate Comparison (%)',
                    font: { size: 16, weight: 'bold' }
                }
            }
        }
    });
}

// 3. Auction Spending Chart
function createAuctionSpendingChart(teamStats) {
    const ctx = document.getElementById('auctionSpendingChart').getContext('2d');
    
    const teams = Object.keys(teamStats);
    const spending = teams.map(team => teamStats[team].auction_spent);
    
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: teams,
            datasets: [{
                label: 'Auction Spent (Cr)',
                data: spending,
                backgroundColor: 'rgba(255, 193, 7, 0.8)',
                borderColor: 'rgba(255, 193, 7, 1)',
                borderWidth: 2
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { display: false },
                title: {
                    display: true,
                    text: 'IPL 2026 Auction Investment',
                    font: { size: 16, weight: 'bold' }
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    ticks: {
                        callback: function(value) {
                            return '₹' + value + ' Cr';
                        }
                    }
                }
            }
        }
    });
}

// 4. Batting vs Bowling Chart
function createBattingBowlingChart(teamStats) {
    const ctx = document.getElementById('battingBowlingChart').getContext('2d');
    
    const teams = Object.keys(teamStats);
    const batting = teams.map(team => teamStats[team].avg_runs);
    const bowling = teams.map(team => teamStats[team].avg_wickets);
    
    new Chart(ctx, {
        type: 'line',
        data: {
            labels: teams,
            datasets: [
                {
                    label: 'Avg Runs',
                    data: batting,
                    borderColor: 'rgba(255, 99, 132, 1)',
                    backgroundColor: 'rgba(255, 99, 132, 0.2)',
                    tension: 0.4,
                    fill: true
                },
                {
                    label: 'Avg Wickets',
                    data: bowling,
                    borderColor: 'rgba(54, 162, 235, 1)',
                    backgroundColor: 'rgba(54, 162, 235, 0.2)',
                    tension: 0.4,
                    fill: true
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { position: 'top' },
                title: {
                    display: true,
                    text: 'Batting & Bowling Performance',
                    font: { size: 16, weight: 'bold' }
                }
            }
        }
    });
}

// 5. Radar Chart (Top 5 Teams)
function createRadarChart(teamStats) {
    const ctx = document.getElementById('radarChart').getContext('2d');
    
    // Get top 5 teams by squad strength
    const sortedTeams = Object.entries(teamStats)
        .sort((a, b) => b[1].squad_strength - a[1].squad_strength)
        .slice(0, 5);
    
    const datasets = sortedTeams.map((team, index) => {
        const colors = [
            'rgba(255, 99, 132, 0.5)',
            'rgba(54, 162, 235, 0.5)',
            'rgba(255, 206, 86, 0.5)',
            'rgba(75, 192, 192, 0.5)',
            'rgba(153, 102, 255, 0.5)'
        ];
        
        return {
            label: team[0],
            data: [
                team[1].squad_strength,
                team[1].win_rate,
                team[1].avg_runs,
                team[1].avg_wickets * 10,
                (10 - team[1].avg_economy) * 10
            ],
            backgroundColor: colors[index],
            borderColor: colors[index].replace('0.5', '1'),
            borderWidth: 2
        };
    });
    
    new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Squad Strength', 'Win Rate', 'Avg Runs', 'Wickets', 'Economy'],
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Top 5 Teams - Multi-dimensional Comparison',
                    font: { size: 18, weight: 'bold' }
                },
                legend: {
                    position: 'bottom'
                }
            },
            scales: {
                r: {
                    beginAtZero: true,
                    max: 100
                }
            }
        }
    });
}

// Load data on page load
document.addEventListener('DOMContentLoaded', loadAnalyticsData);