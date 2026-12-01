"""
Data loading and management for NBA Game Predictor
"""

import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
# The daily run owns each season's team games; the API reads the newest season's,
# and builds form from them with the same liveForm functions as the daily run, so
# a Prediction and a Pick for the same teams on the same day differ only in rest
# and back-to-back.
from espnFeed import EASTERN
from liveFiles import LIVE_DIR, latest_season, season_of
from liveForm import TEAM_GAMES_COLUMNS, read_csv, read_text, team_panel, team_state, team_stats
from frozenModel import PICKING_MODEL_PATH
from modelCache import ModelCache
from preprocessing import current_team_state, load_and_clean_data, load_team_games
from featureEngineering import MODEL_FEATURES, create_features

# The training season, used for form while live/ has no team games yet.
FALLBACK_SEASON = '2024-25'


class DataLoader:
    """Handles all data loading and model management"""

    def __init__(self, picking_model_path=PICKING_MODEL_PATH, live_dir=LIVE_DIR,
                 clock=None):
        # clock() returns the current time (timezone-aware), as in the daily run.
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.picking_model_path = picking_model_path
        self.live_dir = Path(live_dir)
        # games_df is the 2024-25 training data. Form (team_state, team_games)
        # is this season's when live/ has team games, else 2024-25's;
        # form_season says which, and form_through is the date of its latest game
        # (None before the season's first game).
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
        Build form from this season's committed team games in live_dir, the
        season being today's (liveFiles.season_of), as the daily run does. From
        1 October until the new season's first game it has no file yet, and form
        starts fresh like the daily run's (Elo 1500, form_through None). While
        live/ has no team games at all (or they cannot be read), fall back to
        2024-25's form so the app keeps working, and say so in form_season.
        """
        season = season_of(self.clock().astimezone(EASTERN).date())
        path, live = self.live_dir / season.team_games_file, None
        # Before the new season's first game its file does not exist, but an
        # earlier season's does: the daily run starts that season from nothing.
        new_season = not path.exists() and latest_season(self.live_dir) is not None
        if path.exists() or new_season:
            try:
                live = read_csv(read_text(path), TEAM_GAMES_COLUMNS, path)
            except Exception as e:
                print(f"⚠️ Could not read {path} ({e}); using {FALLBACK_SEASON} form")

        if live is not None and (len(live) or new_season):
            self.team_state, _ = team_state(live, season)
            self.team_games = team_panel(live, season)
            self.form_season = season.name
        else:
            training_csv = f'{data_dir}/NBA_GAMES.csv'
            self.team_state = current_team_state(training_csv)
            self.team_games = load_team_games(training_csv)
            self.form_season = FALLBACK_SEASON
        latest = self.team_games['GAME_DATE_REAL'].max()
        self.form_through = None if pd.isna(latest) else latest.date().isoformat()

    def get_team_stats(self, team_id: int) -> Optional[dict]:
        """
        The team-stats numbers for one team, from the same team games as the
        form: the season so far, then the last 5 and last 10 games. A known
        team with no games yet gets zeros; an unknown team gets None.
        """
        if self.team_games is None or self.team_map is None or team_id not in self.team_map:
            return None

        return {
            'team_id': team_id,
            'team_name': self.team_map[team_id],
            'abbreviation': self.team_map[team_id],
            **team_stats(self.team_games, team_id),
            'form_season': self.form_season,
            'form_through': self.form_through,
        }
