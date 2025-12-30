from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
import json

app = Flask(__name__)
app.secret_key = 'ipl_2026_prediction_secret_key'

# Initialize database
def init_db():
    conn = sqlite3.connect('ipl_predictions.db')
    c = conn.cursor()
    
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  team1 TEXT,
                  team2 TEXT,
                  venue TEXT,
                  team1_win_prob REAL,
                  team2_win_prob REAL,
                  predicted_score_team1 TEXT,
                  predicted_score_team2 TEXT,
                  key_factors TEXT,
                  prediction_time TIMESTAMP)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS tournament_predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  team_name TEXT,
                  win_probability REAL,
                  squad_strength REAL,
                  predicted_position INTEGER,
                  prediction_time TIMESTAMP)''')
    
    conn.commit()
    conn.close()

# Load all CSV data
def load_data():
    try:
        matches = pd.read_csv('data/matches.csv')
        batsmen = pd.read_csv('data/ipl_batsman.csv')
        bowlers = pd.read_csv('data/ipl_bowler.csv')
        auction = pd.read_csv('data/IPL_Mini_Auction_2026.csv')
        
        print(f"✓ Loaded {len(matches)} matches")
        print(f"✓ Loaded {len(batsmen)} batsman records")
        print(f"✓ Loaded {len(bowlers)} bowler records")
        print(f"✓ Loaded {len(auction)} auction players")
        
        return matches, batsmen, bowlers, auction
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return None, None, None, None

# Calculate team statistics
def calculate_team_stats(matches, batsmen, bowlers, auction):
    teams = matches['team1'].unique()
    team_stats = {}
    
    for team in teams:
        # Match statistics
        team_matches = matches[(matches['team1'] == team) | (matches['team2'] == team)]
        wins = len(matches[matches['match_winner'] == team])
        total = len(team_matches)
        win_rate = wins / total if total > 0 else 0
        
        # Batting statistics
        team_batting = batsmen[batsmen['player_team'] == team]
        avg_runs = team_batting['runs_scored'].mean() if len(team_batting) > 0 else 0
        avg_sr = team_batting['strike_rate'].mean() if len(team_batting) > 0 else 0
        
        # Bowling statistics
        team_bowling = bowlers[bowlers['bowling_team'] == team]
        avg_wickets = team_bowling['wickets_taken'].mean() if len(team_bowling) > 0 else 0
        avg_economy = team_bowling['economy_rate'].mean() if len(team_bowling) > 0 else 0
        
        # Auction data
        team_auction = auction[auction['Team'] == team]
        total_spent = team_auction['Price_Cr'].sum() if len(team_auction) > 0 else 0
        new_players = len(team_auction)
        
        # Squad strength calculation
        squad_strength = (
            win_rate * 30 +
            (avg_runs / 50) * 20 +
            (avg_sr / 150) * 15 +
            (avg_wickets / 2) * 15 +
            (10 - avg_economy) * 10 +
            (total_spent / 50) * 10
        )
        
        team_stats[team] = {
            'win_rate': round(win_rate * 100, 2),
            'matches': total,
            'wins': wins,
            'avg_runs': round(avg_runs, 2),
            'avg_strike_rate': round(avg_sr, 2),
            'avg_wickets': round(avg_wickets, 2),
            'avg_economy': round(avg_economy, 2),
            'auction_spent': round(total_spent, 2),
            'new_players': new_players,
            'squad_strength': round(squad_strength, 2)
        }
    
    return team_stats

# Train match winner prediction model
def train_match_model(matches, team_stats):
    print("🤖 Training Match Winner Prediction Model...")
    
    # Prepare training data
    data = []
    for _, match in matches.iterrows():
        team1 = match['team1']
        team2 = match['team2']
        winner = match['match_winner']
        
        if team1 in team_stats and team2 in team_stats:
            data.append({
                'team1_strength': team_stats[team1]['squad_strength'],
                'team2_strength': team_stats[team2]['squad_strength'],
                'team1_win_rate': team_stats[team1]['win_rate'],
                'team2_win_rate': team_stats[team2]['win_rate'],
                'team1_avg_runs': team_stats[team1]['avg_runs'],
                'team2_avg_runs': team_stats[team2]['avg_runs'],
                'team1_avg_wickets': team_stats[team1]['avg_wickets'],
                'team2_avg_wickets': team_stats[team2]['avg_wickets'],
                'team1_wins': 1 if winner == team1 else 0
            })
    
    df = pd.DataFrame(data)
    
    X = df[['team1_strength', 'team2_strength', 'team1_win_rate', 'team2_win_rate',
            'team1_avg_runs', 'team2_avg_runs', 'team1_avg_wickets', 'team2_avg_wickets']]
    y = df['team1_wins']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    joblib.dump(model, 'match_winner_model.pkl')
    print("✓ Match Winner Model Trained!")
    
    return model

# Train score prediction model
def train_score_model(batsmen):
    print("🤖 Training Score Prediction Model...")
    
    # Group by match and team to get total scores
    match_scores = batsmen.groupby(['match_id', 'player_team']).agg({
        'runs_scored': 'sum',
        'strike_rate': 'mean',
        'balls_faced': 'sum'
    }).reset_index()
    
    X = match_scores[['strike_rate', 'balls_faced']]
    y = match_scores['runs_scored']
    
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    joblib.dump(model, 'score_prediction_model.pkl')
    print("✓ Score Prediction Model Trained!")
    
    return model

# Get all teams from data
def get_all_teams(matches):
    teams = sorted(set(matches['team1'].unique()) | set(matches['team2'].unique()))
    return teams

# Get all venues
def get_all_venues(matches):
    venues = sorted(matches['venue'].unique())
    return venues

@app.route('/')
def index():
    matches, batsmen, bowlers, auction = load_data()
    teams = get_all_teams(matches)
    venues = get_all_venues(matches)
    return render_template('index.html', teams=teams, venues=venues)

@app.route('/predict-match', methods=['POST'])
def predict_match():
    try:
        data = request.json
        team1 = data['team1']
        team2 = data['team2']
        venue = data.get('venue', 'Wankhede Stadium')
        
        # Load data and stats
        matches, batsmen, bowlers, auction = load_data()
        team_stats = calculate_team_stats(matches, batsmen, bowlers, auction)
        
        # Load or train model
        if os.path.exists('match_winner_model.pkl'):
            model = joblib.load('match_winner_model.pkl')
        else:
            model = train_match_model(matches, team_stats)
        
        # Prepare prediction data
        X_pred = pd.DataFrame({
            'team1_strength': [team_stats[team1]['squad_strength']],
            'team2_strength': [team_stats[team2]['squad_strength']],
            'team1_win_rate': [team_stats[team1]['win_rate']],
            'team2_win_rate': [team_stats[team2]['win_rate']],
            'team1_avg_runs': [team_stats[team1]['avg_runs']],
            'team2_avg_runs': [team_stats[team2]['avg_runs']],
            'team1_avg_wickets': [team_stats[team1]['avg_wickets']],
            'team2_avg_wickets': [team_stats[team2]['avg_wickets']]
        })
        
        # Get probabilities
        prob = model.predict_proba(X_pred)[0]
        team1_prob = round(prob[1] * 100, 2)
        team2_prob = round(prob[0] * 100, 2)
        
        # Score predictions
        team1_score = f"{int(team_stats[team1]['avg_runs'] * 4)}-{int(team_stats[team1]['avg_runs'] * 4.5)}"
        team2_score = f"{int(team_stats[team2]['avg_runs'] * 4)}-{int(team_stats[team2]['avg_runs'] * 4.5)}"
        
        # Key factors
        key_factors = [
            {
                'factor': 'Squad Strength',
                'team1_value': team_stats[team1]['squad_strength'],
                'team2_value': team_stats[team2]['squad_strength']
            },
            {
                'factor': 'Win Rate',
                'team1_value': team_stats[team1]['win_rate'],
                'team2_value': team_stats[team2]['win_rate']
            },
            {
                'factor': 'Batting Average',
                'team1_value': team_stats[team1]['avg_runs'],
                'team2_value': team_stats[team2]['avg_runs']
            },
            {
                'factor': 'Bowling Strength',
                'team1_value': team_stats[team1]['avg_wickets'],
                'team2_value': team_stats[team2]['avg_wickets']
            },
            {
                'factor': 'Auction Investment',
                'team1_value': team_stats[team1]['auction_spent'],
                'team2_value': team_stats[team2]['auction_spent']
            }
        ]
        
        # Save prediction
        conn = sqlite3.connect('ipl_predictions.db')
        c = conn.cursor()
        c.execute('''INSERT INTO predictions 
                     (team1, team2, venue, team1_win_prob, team2_win_prob, 
                      predicted_score_team1, predicted_score_team2, key_factors, prediction_time)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                  (team1, team2, venue, team1_prob, team2_prob, 
                   team1_score, team2_score, json.dumps(key_factors), datetime.now()))
        conn.commit()
        conn.close()
        
        return jsonify({
            'success': True,
            'team1_prob': team1_prob,
            'team2_prob': team2_prob,
            'team1_score': team1_score,
            'team2_score': team2_score,
            'key_factors': key_factors,
            'winner': team1 if team1_prob > team2_prob else team2
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/tournament-prediction')
def tournament_prediction():
    matches, batsmen, bowlers, auction = load_data()
    team_stats = calculate_team_stats(matches, batsmen, bowlers, auction)
    
    # Sort teams by squad strength
    sorted_teams = sorted(team_stats.items(), key=lambda x: x[1]['squad_strength'], reverse=True)
    
    predictions = []
    for idx, (team, stats) in enumerate(sorted_teams):
        predictions.append({
            'position': idx + 1,
            'team': team,
            'squad_strength': stats['squad_strength'],
            'win_probability': round((100 - idx * 8), 2),
            'wins': stats['wins'],
            'win_rate': stats['win_rate'],
            'auction_spent': stats['auction_spent']
        })
    
    return render_template('tournament.html', predictions=predictions)

@app.route('/teams')
def teams():
    matches, batsmen, bowlers, auction = load_data()
    team_stats = calculate_team_stats(matches, batsmen, bowlers, auction)
    
    return render_template('teams.html', team_stats=team_stats)

@app.route('/team/<team_name>')
def team_detail(team_name):
    matches, batsmen, bowlers, auction = load_data()
    team_stats = calculate_team_stats(matches, batsmen, bowlers, auction)
    
    # Get team-specific data
    team_auction = auction[auction['Team'] == team_name].to_dict('records')
    team_batsmen = batsmen[batsmen['player_team'] == team_name].groupby('striker').agg({
        'runs_scored': 'sum',
        'balls_faced': 'sum',
        'strike_rate': 'mean'
    }).reset_index().sort_values('runs_scored', ascending=False).head(10).to_dict('records')
    
    team_bowlers = bowlers[bowlers['bowling_team'] == team_name].groupby('bowler').agg({
        'wickets_taken': 'sum',
        'runs_conceded': 'sum',
        'economy_rate': 'mean'
    }).reset_index().sort_values('wickets_taken', ascending=False).head(10).to_dict('records')
    
    return render_template('team_detail.html', 
                         team_name=team_name,
                         stats=team_stats.get(team_name, {}),
                         auction_players=team_auction,
                         top_batsmen=team_batsmen,
                         top_bowlers=team_bowlers)

@app.route('/auction-impact')
def auction_impact():
    matches, batsmen, bowlers, auction = load_data()
    
    # Group by team
    auction_summary = auction.groupby('Team').agg({
        'Price_Cr': 'sum',
        'Player': 'count'
    }).reset_index()
    auction_summary.columns = ['Team', 'Total_Spent', 'Players_Bought']
    auction_summary = auction_summary.sort_values('Total_Spent', ascending=False).to_dict('records')
    
    # Top buys
    top_buys = auction.nlargest(10, 'Price_Cr').to_dict('records')
    
    return render_template('auction.html', 
                         auction_summary=auction_summary,
                         top_buys=top_buys)

@app.route('/history')
def history():
    conn = sqlite3.connect('ipl_predictions.db')
    predictions = pd.read_sql_query('SELECT * FROM predictions ORDER BY id DESC LIMIT 20', conn)
    conn.close()
    return render_template('history.html', predictions=predictions.to_dict('records'))

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/api/analytics-data')
def analytics_api():
    matches, batsmen, bowlers, auction = load_data()
    team_stats = calculate_team_stats(matches, batsmen, bowlers, auction)
    
    return jsonify({'team_stats': team_stats})

if __name__ == '__main__':
    init_db()
    print("=" * 70)
    print("🏏 IPL 2026 WINNER PREDICTION PLATFORM - Starting Application")
    print("=" * 70)
    
    # Load and prepare data on startup
    matches, batsmen, bowlers, auction = load_data()
    if matches is not None:
        team_stats = calculate_team_stats(matches, batsmen, bowlers, auction)
        if not os.path.exists('match_winner_model.pkl'):
            train_match_model(matches, team_stats)
    
    app.run(debug=True, port=5001)