"""
Data loading and management for NBA Game Predictor
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
# The daily run owns the 2026-27 team games; the API reads them, and builds form
# from them with the same liveForm functions as the daily run, so a Prediction
# and a Pick for the same teams on the same day differ only in rest and back-to-back.
from liveFiles import LIVE_DIR, TEAM_GAMES_FILE
from liveForm import (SEASON_FIRST_SLATE, TEAM_GAMES_COLUMNS, read_csv, read_text, team_form,
                      team_state)
from frozenModel import PICKING_MODEL_PATH
from modelCache import ModelCache
from preprocessing import current_team_state, load_and_clean_data, load_team_games
from featureEngineering import MODEL_FEATURES, create_features

LIVE_SEASON = '2026-27'
# The training season, used for form while live/ has no 2026-27 team games yet.
FALLBACK_SEASON = '2024-25'


class DataLoader:
    """Handles all data loading and model management"""

    def __init__(self, picking_model_path=PICKING_MODEL_PATH, live_dir=LIVE_DIR):
        self.picking_model_path = picking_model_path
        self.live_dir = Path(live_dir)
        # games_df is the 2024-25 training data. Form (team_state, team_games)
        # is 2026-27's when live/ has team games, else 2024-25's; form_season
        # says which, and form_through is the date of its latest game.
        self.games_df: Optional[pd.DataFrame] = None
        self.teams_df: Optional[pd.DataFrame] = None
        self.team_map: Optional[Dict] = None
        self.features: Optional[List[str]] = None
        self.team_state: Optional[pd.DataFrame] = None
        self.team_games: Optional[pd.DataFrame] = None
        self.form_season: Optional[str] = None
        self.form_through: Optional[str] = None
        self.model_cache: Optional[ModelCache] = None

    def load_teams_data(self, data_dir: str = 'Data') -> Tuple[pd.DataFrame, Dict]:
        """Load teams data and create team mapping"""
        teams_df = pd.read_csv(f'{data_dir}/NBA_TEAMS.csv')
        team_map = dict(zip(teams_df['id'], teams_df['abbreviation']))
        return teams_df, team_map
    
    def load_games_data(self, data_dir: str = 'Data') -> pd.DataFrame:
        """Load and process games data"""
        games_df = load_and_clean_data(f'{data_dir}/NBA_GAMES.csv')
        games_df = create_features(games_df)
        return games_df
    
    def get_features_list(self) -> List[str]:
        """
        The features the models train on.

        Defined in featureEngineering so that training, evaluation and live
        predictions cannot drift apart.
        """
        return list(MODEL_FEATURES)

    async def load_all_data(self, data_dir: str = 'Data', cache_dir: str = 'model_cache') -> bool:
        """Load all data and models"""
        try:
            print("🚀 Loading NBA data and models...")
            
            # Load teams data
            self.teams_df, self.team_map = self.load_teams_data(data_dir)
            
            # Load and process games data
            self.games_df = self.load_games_data(data_dir)
            self.features = self.get_features_list()

            # Each team's form and rating going into their next game, which is
            # what a prediction for an unscheduled matchup has to work from.
            self.load_form(data_dir)
            print(f"🏀 Form: {self.form_season} season, through {self.form_through}")

            # Load models
            await self.load_models(cache_dir)
            
            print("✅ Data loaded successfully!")
            print(f"📊 Games: {len(self.games_df) if self.games_df is not None else 0}")
            print(f"🏀 Teams: {len(self.teams_df) if self.teams_df is not None else 0}")
            print(f"📐 Features: {len(self.features)}")
            print(f"🧠 Models: {len(self.model_cache.models) if self.model_cache else 0}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    async def load_models(self, cache_dir: str = 'model_cache') -> bool:
        """Load or initialize model cache"""
        try:
            self.model_cache = ModelCache(cache_dir=cache_dir,
                                          picking_model_path=self.picking_model_path)
            
            # Try to load cached models
            if self.model_cache.load_models(filename="cached_models.pkl"):
                print("✅ All pre-trained models loaded successfully!")
                print(f"📈 Available models: {self.model_cache.get_available_models()}")
                return True
            elif self.model_cache.load_models(filename="traditional_models.pkl"):
                print("✅ Traditional ML models loaded successfully!")
                print(f"📈 Available models: {self.model_cache.get_available_models()}")
                return True
            else:
                print("ℹ️ Only the frozen logistic regression is loaded - "
                      "other models train on first request")
                # Keep model_cache initialized for training
                return False
                
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            self.model_cache = None
            return False

    def load_form(self, data_dir: str = 'Data') -> None:
        """
        Build form from the committed 2026-27 team games in live_dir. While
        there are none (or they cannot be read), fall back to 2024-25's form so
        the app keeps working, and say so in form_season.
        """
        path = self.live_dir / TEAM_GAMES_FILE
        try:
            live = read_csv(read_text(path), TEAM_GAMES_COLUMNS, path)
        except Exception as e:
            print(f"⚠️ Could not read {path} ({e}); using {FALLBACK_SEASON} form")
            live = None

        if live is not None and len(live):
            self.team_state, _ = team_state(live)
            self.team_games = load_team_games(str(path), SEASON_FIRST_SLATE.isoformat())
            self.form_season = LIVE_SEASON
        else:
            training_csv = f'{data_dir}/NBA_GAMES.csv'
            self.team_state = current_team_state(training_csv)
            self.team_games = load_team_games(training_csv)
            self.form_season = FALLBACK_SEASON
        self.form_through = self.team_games['GAME_DATE_REAL'].max().date().isoformat()

    def team_form(self, team_id: int) -> pd.Series:
        """
        A team's state going into its next game, as the daily run reads it for
        a Pick. A team with no games in the form has a 1500 Elo and no form yet.
        """
        return team_form(self.team_state, team_id)

    def get_team_stats(self, team_id: int) -> Optional[dict]:
        """
        The team-stats numbers for one team, from the same team games as the
        form: the season so far, then the last 5 and last 10 games. A known
        team with no games yet gets zeros; an unknown team gets None.
        """
        if self.team_games is None or self.team_map is None or team_id not in self.team_map:
            return None

        games = (self.team_games[self.team_games['Team_ID'] == team_id]
                 .sort_values(['GAME_DATE_REAL', 'Game_ID'], ascending=False))
        last_5, last_10 = games.head(5), games.head(10)

        def mean(frame, column):
            return float(frame[column].mean()) if len(frame) else 0.0

        def wins(frame):
            return int(frame['WON'].sum())

        return {
            'team_id': team_id,
            'team_name': self.team_map[team_id],
            'abbreviation': self.team_map[team_id],
            'season_wins': wins(games),
            'season_games': len(games),
            'season_win_pct': mean(games, 'WON'),
            'season_pts': mean(games, 'PTS'),
            'season_fg_pct': mean(games, 'FG_PCT'),
            'season_fg3_pct': mean(games, 'FG3_PCT'),
            'season_ft_pct': mean(games, 'FT_PCT'),
            'last_5_wins': wins(last_5),
            'last_5_games': len(last_5),
            'last_5_pts': mean(last_5, 'PTS'),
            'last_5_fg_pct': mean(last_5, 'FG_PCT'),
            'last_5_fg3_pct': mean(last_5, 'FG3_PCT'),
            'last_5_ft_pct': mean(last_5, 'FT_PCT'),
            'last_5_reb': mean(last_5, 'REB'),
            'last_5_ast': mean(last_5, 'AST'),
            'last_5_tov': mean(last_5, 'TOV'),
            'last_10_wins': wins(last_10),
            'last_10_games': len(last_10),
            'form_season': self.form_season,
            'form_through': self.form_through,
        }
