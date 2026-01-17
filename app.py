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
from collections import Counter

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
    
    conn.commit()
    conn.close()

# Load and merge all data
def load_data():
    try:
        print("\n📊 Loading datasets from local files...")
        
        # Load all match files
        matches_list = []
        match_files = [
            'data/matches_updated_ipl_upto_2025.csv',
            'data/matches_updated_mens_ipl.csv'
        ]
        
        for file in match_files:
            if os.path.exists(file):
                df = pd.read_csv(file)
                matches_list.append(df)
                print(f"✓ Loaded {len(df)} matches from {os.path.basename(file)}")
        
        if matches_list:
            matches = pd.concat(matches_list, ignore_index=True)
            matches = matches.drop_duplicates(subset=['matchId'], keep='first')
            print(f"✓ Total unique matches: {len(matches)}")
        else:
            return None, None, None
        
        # Load all delivery files
        deliveries_list = []
        delivery_files = [
            'data/deliveries_updated_ipl_upto_2025.csv',
            'data/deliveries_updated_mens_ipl.csv',
            'data/IPL_ball_by_ball_updated.csv'
        ]
        
        for file in delivery_files:
            if os.path.exists(file):
                df = pd.read_csv(file)
                deliveries_list.append(df)
                print(f"✓ Loaded {len(df)} deliveries from {os.path.basename(file)}")
        
        if deliveries_list:
            deliveries = pd.concat(deliveries_list, ignore_index=True)
            deliveries = deliveries.drop_duplicates(
                subset=['matchId', 'inning', 'over', 'ball'], 
                keep='first'
            )
            print(f"✓ Total unique deliveries: {len(deliveries)}")
        else:
            return matches, None, None
        
        # Load auction data
        auction_file = 'data/IPL_Mini_Auction_2026.csv'
        if os.path.exists(auction_file):
            auction = pd.read_csv(auction_file)
            print(f"✓ Loaded {len(auction)} auction records")
        else:
            auction = pd.DataFrame()
        
        print("✅ All data loaded successfully!\n")
        return matches, deliveries, auction
        
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return None, None, None

# Extract batting statistics
def get_batting_stats(deliveries):
    batting = deliveries.groupby(['batting_team', 'batsman']).agg({
        'batsman_runs': 'sum',
        'matchId': 'nunique'
    }).reset_index()
    
    batting.columns = ['team', 'player', 'total_runs', 'matches']
    batting['avg_runs'] = batting['total_runs'] / batting['matches']
    
    balls_faced = deliveries[deliveries['isWide'].isna()].groupby(['batting_team', 'batsman']).size().reset_index(name='balls_faced')
    batting = batting.merge(balls_faced, left_on=['team', 'player'], right_on=['batting_team', 'batsman'], how='left')
    batting['strike_rate'] = (batting['total_runs'] / batting['balls_faced'] * 100).fillna(0)
    
    return batting

# Extract bowling statistics
def get_bowling_stats(deliveries):
    wickets = deliveries[deliveries['player_dismissed'].notna()].groupby(['bowling_team', 'bowler']).size().reset_index(name='wickets')
    
    bowling = deliveries.groupby(['bowling_team', 'bowler']).agg({
        'batsman_runs': 'sum',
        'extras': 'sum',
        'matchId': 'nunique'
    }).reset_index()
    
    bowling.columns = ['team', 'bowler', 'runs_conceded', 'extras_conceded', 'matches']
    bowling = bowling.merge(wickets, left_on=['team', 'bowler'], right_on=['bowling_team', 'bowler'], how='left')
    bowling['wickets'] = bowling['wickets'].fillna(0)
    
    overs_bowled = deliveries[deliveries['isWide'].isna()].groupby(['bowling_team', 'bowler']).size().reset_index(name='balls_bowled')
    bowling = bowling.merge(overs_bowled, left_on=['team', 'bowler'], right_on=['bowling_team', 'bowler'], how='left')
    bowling['overs'] = (bowling['balls_bowled'] / 6).fillna(0)
    bowling['economy'] = (bowling['runs_conceded'] / bowling['overs']).replace([np.inf, -np.inf], 0).fillna(0)
    bowling['avg_wickets'] = bowling['wickets'] / bowling['matches']
    
    return bowling

# Current IPL teams
CURRENT_TEAMS = [
    'Mumbai Indians', 'Chennai Super Kings', 'Royal Challengers Bangalore',
    'Kolkata Knight Riders', 'Delhi Capitals', 'Rajasthan Royals',
    'Punjab Kings', 'Sunrisers Hyderabad', 'Lucknow Super Giants',
    'Gujarat Titans'
]

# Calculate team statistics
def calculate_team_stats(matches, deliveries, auction):
    batting_stats = get_batting_stats(deliveries)
    bowling_stats = get_bowling_stats(deliveries)
    
    teams = [t for t in matches['team1'].unique() if t in CURRENT_TEAMS]
    team_stats = {}
    
    for team in teams:
        team_matches = matches[(matches['team1'] == team) | (matches['team2'] == team)]
        wins = len(matches[matches['winner'] == team])
        total = len(team_matches)
        win_rate = wins / total if total > 0 else 0
        
        team_batting = batting_stats[batting_stats['team'] == team]
        avg_runs = team_batting['avg_runs'].mean() if len(team_batting) > 0 else 0
        avg_sr = team_batting['strike_rate'].mean() if len(team_batting) > 0 else 0
        
        team_bowling = bowling_stats[bowling_stats['team'] == team]
        avg_wickets = team_bowling['avg_wickets'].mean() if len(team_bowling) > 0 else 0
        avg_economy = team_bowling['economy'].mean() if len(team_bowling) > 0 else 0
        
        team_auction = auction[auction['Team'] == team]
        total_spent = team_auction['Price_Cr'].sum() if len(team_auction) > 0 else 0
        new_players = len(team_auction)
        
        squad_strength = (
            win_rate * 30 +
            min(avg_runs / 50, 1) * 20 +
            min(avg_sr / 150, 1) * 15 +
            min(avg_wickets / 2, 1) * 15 +
            min((10 - avg_economy) / 10, 1) * 10 +
            min(total_spent / 50, 1) * 10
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

# Train model
def train_match_model(matches, team_stats):
    matches_filtered = matches[
        (matches['team1'].isin(CURRENT_TEAMS)) & 
        (matches['team2'].isin(CURRENT_TEAMS))
    ]
    
    data = []
    for _, match in matches_filtered.iterrows():
        team1 = match['team1']
        team2 = match['team2']
        winner = match['winner']
        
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
    
    return model

def get_all_teams():
    return CURRENT_TEAMS

def get_all_venues(matches):
    venues = sorted(matches['venue'].unique())
    return [v for v in venues if pd.notna(v)][:30]

# ROUTES

@app.route('/')
def index():
    matches, deliveries, auction = load_data()
    if matches is None:
        return "Error loading data", 500
    teams = get_all_teams()
    venues = get_all_venues(matches)
    return render_template('index.html', teams=teams, venues=venues)

@app.route('/predict-match', methods=['POST'])
def predict_match():
    try:
        data = request.json
        team1 = data['team1']
        team2 = data['team2']
        venue = data.get('venue', 'Wankhede Stadium')
        
        matches, deliveries, auction = load_data()
        team_stats = calculate_team_stats(matches, deliveries, auction)
        
        if os.path.exists('match_winner_model.pkl'):
            model = joblib.load('match_winner_model.pkl')
        else:
            model = train_match_model(matches, team_stats)
        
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
        
        prob = model.predict_proba(X_pred)[0]
        team1_prob = round(prob[1] * 100, 2)
        team2_prob = round(prob[0] * 100, 2)
        
        team1_score = f"{int(team_stats[team1]['avg_runs'] * 4)}-{int(team_stats[team1]['avg_runs'] * 4.5)}"
        team2_score = f"{int(team_stats[team2]['avg_runs'] * 4)}-{int(team_stats[team2]['avg_runs'] * 4.5)}"
        
        key_factors = [
            {'factor': 'Squad Strength', 'team1_value': team_stats[team1]['squad_strength'], 'team2_value': team_stats[team2]['squad_strength']},
            {'factor': 'Win Rate', 'team1_value': team_stats[team1]['win_rate'], 'team2_value': team_stats[team2]['win_rate']},
            {'factor': 'Batting Average', 'team1_value': team_stats[team1]['avg_runs'], 'team2_value': team_stats[team2]['avg_runs']},
            {'factor': 'Bowling Strength', 'team1_value': team_stats[team1]['avg_wickets'], 'team2_value': team_stats[team2]['avg_wickets']},
            {'factor': 'Auction Investment', 'team1_value': team_stats[team1]['auction_spent'], 'team2_value': team_stats[team2]['auction_spent']}
        ]
        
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
    matches, deliveries, auction = load_data()
    team_stats = calculate_team_stats(matches, deliveries, auction)
    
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
    matches, deliveries, auction = load_data()
    team_stats = calculate_team_stats(matches, deliveries, auction)
    return render_template('teams.html', team_stats=team_stats)

@app.route('/team/<team_name>')
def team_detail(team_name):
    matches, deliveries, auction = load_data()
    team_stats = calculate_team_stats(matches, deliveries, auction)
    
    batting = get_batting_stats(deliveries)
    team_batsmen = batting[batting['team'] == team_name].nlargest(10, 'total_runs').to_dict('records')
    
    bowling = get_bowling_stats(deliveries)
    team_bowlers = bowling[bowling['team'] == team_name].nlargest(10, 'wickets').to_dict('records')
    
    team_auction = auction[auction['Team'] == team_name].to_dict('records')
    
    return render_template('team_detail.html', 
                         team_name=team_name,
                         stats=team_stats.get(team_name, {}),
                         auction_players=team_auction,
                         top_batsmen=team_batsmen,
                         top_bowlers=team_bowlers)

@app.route('/auction-impact')
def auction_impact():
    matches, deliveries, auction = load_data()
    
    auction_summary = auction.groupby('Team').agg({
        'Price_Cr': 'sum',
        'Player': 'count'
    }).reset_index()
    auction_summary.columns = ['Team', 'Total_Spent', 'Players_Bought']
    auction_summary = auction_summary.sort_values('Total_Spent', ascending=False).to_dict('records')
    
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
    matches, deliveries, auction = load_data()
    team_stats = calculate_team_stats(matches, deliveries, auction)
    return jsonify({'team_stats': team_stats})

# NEW FEATURE ROUTES

@app.route('/head-to-head')
def head_to_head():
    teams = get_all_teams()
    return render_template('head_to_head.html', teams=teams)

@app.route('/api/head-to-head-data', methods=['POST'])
def head_to_head_data():
    try:
        data = request.json
        team1 = data['team1']
        team2 = data['team2']
        
        matches, deliveries, auction = load_data()
        
        # Filter head-to-head matches
        h2h = matches[
            ((matches['team1'] == team1) & (matches['team2'] == team2)) |
            ((matches['team1'] == team2) & (matches['team2'] == team1))
        ]
        
        total_matches = len(h2h)
        team1_wins = len(h2h[h2h['winner'] == team1])
        team2_wins = len(h2h[h2h['winner'] == team2])
        
        # Recent form (last 10 matches)
        recent = h2h.tail(10)
        recent_team1_wins = len(recent[recent['winner'] == team1])
        recent_team2_wins = len(recent[recent['winner'] == team2])
        
        # Venue breakdown
        venue_stats = h2h.groupby('venue')['winner'].apply(
            lambda x: {
                'total': len(x),
                'team1_wins': (x == team1).sum(),
                'team2_wins': (x == team2).sum()
            }
        ).to_dict()
        
        # Season-wise performance
        season_stats = h2h.groupby('season')['winner'].apply(
            lambda x: {
                'team1_wins': (x == team1).sum(),
                'team2_wins': (x == team2).sum()
            }
        ).to_dict()
        
        return jsonify({
            'success': True,
            'total_matches': total_matches,
            'team1_wins': team1_wins,
            'team2_wins': team2_wins,
            'team1_win_percentage': round(team1_wins / total_matches * 100, 2) if total_matches > 0 else 0,
            'team2_win_percentage': round(team2_wins / total_matches * 100, 2) if total_matches > 0 else 0,
            'recent_team1_wins': recent_team1_wins,
            'recent_team2_wins': recent_team2_wins,
            'venue_stats': venue_stats,
            'season_stats': season_stats
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/venue-analysis')
def venue_analysis():
    matches, deliveries, auction = load_data()
    venues = get_all_venues(matches)
    teams = get_all_teams()
    return render_template('venue_analysis.html', venues=venues, teams=teams)

@app.route('/api/venue-analysis-data', methods=['POST'])
def venue_analysis_data():
    try:
        data = request.json
        venue = data.get('venue')
        team = data.get('team')
        
        matches, deliveries, auction = load_data()
        
        # Filter by venue
        venue_matches = matches[matches['venue'] == venue]
        
        if team:
            # Team-specific venue analysis
            team_venue_matches = venue_matches[
                (venue_matches['team1'] == team) | (venue_matches['team2'] == team)
            ]
            team_wins = len(team_venue_matches[team_venue_matches['winner'] == team])
            total_played = len(team_venue_matches)
            win_rate = round(team_wins / total_played * 100, 2) if total_played > 0 else 0
            
            return jsonify({
                'success': True,
                'venue': venue,
                'team': team,
                'matches_played': total_played,
                'wins': team_wins,
                'win_rate': win_rate
            })
        else:
            # Overall venue statistics
            total_matches = len(venue_matches)
            
            # Toss impact
            bat_first_wins = len(venue_matches[
                (venue_matches['toss_decision'] == 'bat') & 
                (venue_matches['winner'] == venue_matches['toss_winner'])
            ])
            bowl_first_wins = len(venue_matches[
                (venue_matches['toss_decision'] == 'bowl') &
                (venue_matches['winner'] == venue_matches['toss_winner'])
            ])
            
            # Team performance at venue
            team_performance = {}
            for t in CURRENT_TEAMS:
                t_matches = venue_matches[(venue_matches['team1'] == t) | (venue_matches['team2'] == t)]
                t_wins = len(t_matches[t_matches['winner'] == t])
                t_total = len(t_matches)
                if t_total > 0:
                    team_performance[t] = {
                        'matches': t_total,
                        'wins': t_wins,
                        'win_rate': round(t_wins / t_total * 100, 2)
                    }
            
            return jsonify({
                'success': True,
                'venue': venue,
                'total_matches': total_matches,
                'bat_first_wins': bat_first_wins,
                'bowl_first_wins': bowl_first_wins,
                'toss_advantage': 'Bat First' if bat_first_wins > bowl_first_wins else 'Bowl First',
                'team_performance': team_performance
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/season-trends')
def season_trends():
    matches, deliveries, auction = load_data()
    
    # Get season-wise winners
    season_winners = matches.groupby('season')['winner'].apply(
        lambda x: x.value_counts().index[0] if len(x) > 0 else 'N/A'
    ).to_dict()
    
    # Season-wise team performance
    teams = get_all_teams()
    season_data = {}
    
    for season in sorted(matches['season'].unique()):
        season_matches = matches[matches['season'] == season]
        season_data[season] = {
            'winner': season_winners.get(season, 'N/A'),
            'total_matches': len(season_matches),
            'teams_participated': len(set(season_matches['team1'].tolist() + season_matches['team2'].tolist()))
        }
    
    return render_template('season_trends.html', 
                         season_data=season_data,
                         teams=teams)

@app.route('/api/season-trends-data', methods=['POST'])
def season_trends_data():
    try:
        data = request.json
        team = data.get('team')
        
        matches, deliveries, auction = load_data()
        
        # Team performance by season
        team_seasons = {}
        for season in sorted(matches['season'].unique()):
            season_matches = matches[
                (matches['season'] == season) &
                ((matches['team1'] == team) | (matches['team2'] == team))
            ]
            wins = len(season_matches[season_matches['winner'] == team])
            total = len(season_matches)
            
            if total > 0:
                team_seasons[season] = {
                    'matches': total,
                    'wins': wins,
                    'win_rate': round(wins / total * 100, 2)
                }
        
        return jsonify({
            'success': True,
            'team': team,
            'season_performance': team_seasons
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/toss-impact')
def toss_impact():
    matches, deliveries, auction = load_data()
    venues = get_all_venues(matches)
    return render_template('toss_impact.html', venues=venues)

@app.route('/api/toss-impact-data', methods=['POST'])
def toss_impact_data():
    try:
        data = request.json
        venue = data.get('venue', 'all')
        
        matches, deliveries, auction = load_data()
        
        if venue != 'all':
            filtered_matches = matches[matches['venue'] == venue]
        else:
            filtered_matches = matches
        
        total_matches = len(filtered_matches)
        
        # Toss winner becomes match winner
        toss_match_winner = len(filtered_matches[
            filtered_matches['toss_winner'] == filtered_matches['winner']
        ])
        
        # Bat first advantage
        bat_first = filtered_matches[filtered_matches['toss_decision'] == 'bat']
        bat_first_wins = len(bat_first[bat_first['toss_winner'] == bat_first['winner']])
        bat_first_total = len(bat_first)
        
        # Bowl first advantage
        bowl_first = filtered_matches[filtered_matches['toss_decision'] == 'bowl']
        bowl_first_wins = len(bowl_first[bowl_first['toss_winner'] == bowl_first['winner']])
        bowl_first_total = len(bowl_first)
        
        return jsonify({
            'success': True,
            'venue': venue,
            'total_matches': total_matches,
            'toss_match_winner': toss_match_winner,
            'toss_advantage_percentage': round(toss_match_winner / total_matches * 100, 2) if total_matches > 0 else 0,
            'bat_first_wins': bat_first_wins,
            'bat_first_total': bat_first_total,
            'bat_first_win_rate': round(bat_first_wins / bat_first_total * 100, 2) if bat_first_total > 0 else 0,
            'bowl_first_wins': bowl_first_wins,
            'bowl_first_total': bowl_first_total,
            'bowl_first_win_rate': round(bowl_first_wins / bowl_first_total * 100, 2) if bowl_first_total > 0 else 0,
            'recommendation': 'Bat First' if (bat_first_wins / bat_first_total if bat_first_total > 0 else 0) > (bowl_first_wins / bowl_first_total if bowl_first_total > 0 else 0) else 'Bowl First'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/player-performance')
def player_performance():
    return render_template('player_performance.html')

@app.route('/api/player-search', methods=['POST'])
def player_search():
    try:
        data = request.json
        player_name = data.get('player_name', '').strip()
        
        matches, deliveries, auction = load_data()
        
        # Search in batting stats
        batting = get_batting_stats(deliveries)
        player_batting = batting[batting['player'].str.contains(player_name, case=False, na=False)]
        
        if len(player_batting) > 0:
            player_batting = player_batting.nlargest(1, 'total_runs').iloc[0]
            
            # Get season-wise performance
            player_deliveries = deliveries[deliveries['batsman'] == player_batting['player']]
            
            # Merge with matches to get season
            player_deliveries = player_deliveries.merge(
                matches[['matchId', 'season']], 
                on='matchId', 
                how='left'
            )
            
            season_performance = player_deliveries.groupby('season').agg({
                'batsman_runs': 'sum',
                'matchId': 'nunique'
            }).reset_index()
            season_performance.columns = ['season', 'runs', 'matches']
            
            return jsonify({
                'success': True,
                'player': player_batting['player'],
                'total_runs': int(player_batting['total_runs']),
                 'matches': int(player_batting['matches']),
                'average': round(player_batting['avg_runs'], 2),
                'strike_rate': round(player_batting['strike_rate'], 2),
                'season_performance': season_performance.to_dict('records')
            })
        else:
            return jsonify({'success': False, 'error': 'Player not found'})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/ipl-timeline')
def ipl_timeline():
    matches, deliveries, auction = load_data()
    
    # Get season-wise data
    seasons = sorted(matches['season'].unique())
    timeline_data = []
    
    for season in seasons:
        season_matches = matches[matches['season'] == season]
        
        # Winner
        winners = season_matches['winner'].value_counts()
        winner = winners.index[0] if len(winners) > 0 else 'N/A'
        
        # Top scorer (from deliveries)
        season_deliveries = deliveries.merge(
            matches[matches['season'] == season][['matchId']], 
            on='matchId'
        )
        
        top_scorer_data = season_deliveries.groupby('batsman')['batsman_runs'].sum()
        top_scorer = top_scorer_data.idxmax() if len(top_scorer_data) > 0 else 'N/A'
        top_scorer_runs = int(top_scorer_data.max()) if len(top_scorer_data) > 0 else 0
        
        # Top wicket taker
        season_wickets = season_deliveries[season_deliveries['player_dismissed'].notna()]
        top_bowler_data = season_wickets.groupby('bowler').size()
        top_bowler = top_bowler_data.idxmax() if len(top_bowler_data) > 0 else 'N/A'
        top_bowler_wickets = int(top_bowler_data.max()) if len(top_bowler_data) > 0 else 0
        
        timeline_data.append({
            'season': season,
            'winner': winner,
            'total_matches': len(season_matches),
            'top_scorer': top_scorer,
            'top_scorer_runs': top_scorer_runs,
            'top_bowler': top_bowler,
            'top_bowler_wickets': top_bowler_wickets
        })
    
    return render_template('ipl_timeline.html', timeline_data=timeline_data)

if __name__ == '__main__':
    init_db()
    print("=" * 70)
    print("🏏 IPL 2026 WINNER PREDICTION PLATFORM - Starting Application")
    print("=" * 70)
    
    matches, deliveries, auction = load_data()
    if matches is not None and deliveries is not None:
        team_stats = calculate_team_stats(matches, deliveries, auction)
        if not os.path.exists('match_winner_model.pkl'):
            train_match_model(matches, team_stats)
    
    app.run(debug=True, port=5001)