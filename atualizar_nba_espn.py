import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import Ridge

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

MAPA_SIGLAS = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
}


def norm_sigla(sigla):
    s = str(sigla).upper().strip()
    return MAPA_SIGLAS.get(s, s)


def get_json(url, tentativas=3):
    for i in range(tentativas):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.8 * (i + 1))
    return None


def parse_int(val):
    try:
        return int(float(str(val).strip()))
    except Exception:
        return 0


def parse_min(val):
    s = str(val).strip()
    if not s or s in ("--", "-"):
        return 0.0
    if ":" in s:
        partes = s.split(":")
        return parse_int(partes[0]) + parse_int(partes[1]) / 60.0
    try:
        return float(s)
    except Exception:
        return 0.0


def parse_par(val):
    """Converte '10-22' em (10, 22)."""
    s = str(val).strip()
    if "-" in s:
        p = s.split("-")
        return parse_int(p[0]), parse_int(p[1])
    return 0, 0


def listar_datas_temporada(inicio, fim):
    datas = []
    atual = inicio
    while atual <= fim:
        datas.append(atual.strftime("%Y%m%d"))
        atual += timedelta(days=1)
    return datas


def buscar_eventos_data(data_str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={data_str}"
    dados = get_json(url)
    if not dados:
        return [], []

    finalizados = []
    todos_do_dia = []

    for ev in dados.get("events", []):
        # type == 2 representa Temporada Regular (ignora pré-temporada)
        if ev.get("season", {}).get("type") != 2:
            continue

        comp = ev.get("competitions", [{}])[0]
        competitors = comp.get("competitors", [])
        if len(competitors) != 2:
            continue

        casa = next((c for c in competitors if c.get("homeAway") == "home"), None)
        vis = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not casa or not vis:
            continue

        st = ev.get("status", {}).get("type", {})
        state = st.get("state", "pre")
        mapa_st = {"pre": "scheduled", "in": "live", "post": "final"}

        rec_casa = next((r.get("summary", "0-0") for r in casa.get("records", []) if r.get("type") == "total"), "0-0")
        rec_vis = next((r.get("summary", "0-0") for r in vis.get("records", []) if r.get("type") == "total"), "0-0")

        todos_do_dia.append({
            "game_id": str(ev.get("id")),
            "casa": norm_sigla(casa.get("team", {}).get("abbreviation", "")),
            "visitante": norm_sigla(vis.get("team", {}).get("abbreviation", "")),
            "horario_utc": ev.get("date", ""),
            "status": mapa_st.get(state, "scheduled"),
            "status_texto": st.get("shortDetail", ""),
            "placar_casa": parse_int(casa.get("score", 0)),
            "placar_visitante": parse_int(vis.get("score", 0)),
            "record_casa": rec_casa,
            "record_visitante": rec_vis,
        })

        if state == "post":
            finalizados.append({
                "event_id": str(ev.get("id")),
                "game_date": f"{data_str[:4]}-{data_str[4:6]}-{data_str[6:]}",
            })

    return finalizados, todos_do_dia


def buscar_boxscore_jogo(info_jogo):
    event_id = info_jogo["event_id"]
    game_date = info_jogo["game_date"]
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    dados = get_json(url)
    if not dados:
        return None

    header_comp = dados.get("header", {}).get("competitions", [{}])[0]
    competitors = header_comp.get("competitors", [])
    if len(competitors) != 2:
        return None

    periodos = parse_int(header_comp.get("status", {}).get("period", 4))
    min_equipe = 240.0 + max(0, periodos - 4) * 25.0

    info_times = {}
    for c in competitors:
        sigla = norm_sigla(c.get("team", {}).get("abbreviation", ""))
        info_times[sigla] = {
            "is_home": 1 if c.get("homeAway") == "home" else 0,
            "pts": parse_int(c.get("score", 0)),
            "fga": 0,
            "fta": 0,
            "oreb": 0,
            "tov": 0,
        }

    siglas_jogo = list(info_times.keys())
    if len(siglas_jogo) != 2:
        return None

    box = dados.get("boxscore", {})

    # 1. Extrai estatísticas dos jogadores
    linhas_jogadores = []
    soma_jogadores_time = {s: {"fga": 0, "fta": 0, "oreb": 0, "tov": 0} for s in siglas_jogo}

    for bloco in box.get("players", []):
        sigla = norm_sigla(bloco.get("team", {}).get("abbreviation", ""))
        if sigla not in info_times:
            continue
        opp = siglas_jogo[1] if siglas_jogo[0] == sigla else siglas_jogo[0]
        is_home = info_times[sigla]["is_home"]

        stats_grupos = bloco.get("statistics", [])
        if not stats_grupos:
            continue
        labels = [str(l).upper() for l in stats_grupos[0].get("labels", [])]

        for ath in stats_grupos[0].get("athletes", []):
            if ath.get("didNotPlay"):
                continue
            vals = ath.get("stats", [])
            if not vals or len(vals) != len(labels):
                continue

            mapa = dict(zip(labels, vals))
            mins = parse_min(mapa.get("MIN", "0"))
            if mins <= 0:
                continue

            _, fga = parse_par(mapa.get("FG", "0-0"))
            fg3m, _ = parse_par(mapa.get("3PT", "0-0"))
            _, fta = parse_par(mapa.get("FT", "0-0"))
            oreb = parse_int(mapa.get("OREB", 0))
            reb = parse_int(mapa.get("REB", 0))
            ast = parse_int(mapa.get("AST", 0))
            tov = parse_int(mapa.get("TO", 0))
            pts = parse_int(mapa.get("PTS", 0))

            soma_jogadores_time[sigla]["fga"] += fga
            soma_jogadores_time[sigla]["fta"] += fta
            soma_jogadores_time[sigla]["oreb"] += oreb
            soma_jogadores_time[sigla]["tov"] += tov

            atleta_info = ath.get("athlete", {})
            linhas_jogadores.append({
                "PLAYER_ID": str(atleta_info.get("id", "")),
                "PLAYER_NAME": str(atleta_info.get("displayName", "")),
                "TEAM": sigla,
                "OPP": opp,
                "IS_HOME": is_home,
                "GAME_DATE": game_date,
                "MIN": mins,
                "PTS": pts,
                "REB": reb,
                "AST": ast,
                "FG3M": fg3m,
            })

    # 2. Extrai estatísticas de equipe (com fallback para soma dos jogadores)
    for bloco_t in box.get("teams", []):
        sigla = norm_sigla(bloco_t.get("team", {}).get("abbreviation", ""))
        if sigla not in info_times:
            continue
        stats_dict = {s.get("name", ""): s.get("displayValue", "") for s in bloco_t.get("statistics", [])}

        _, fga = parse_par(stats_dict.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
        _, fta = parse_par(stats_dict.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
        oreb = parse_int(stats_dict.get("offensiveRebounds", 0))
        tov = parse_int(stats_dict.get("totalTurnovers", stats_dict.get("turnovers", 0)))

        info_times[sigla]["fga"] = fga if fga > 0 else soma_jogadores_time[sigla]["fga"]
        info_times[sigla]["fta"] = fta if fta > 0 else soma_jogadores_time[sigla]["fta"]
        info_times[sigla]["oreb"] = oreb if oreb > 0 else soma_jogadores_time[sigla]["oreb"]
        info_times[sigla]["tov"] = tov if tov > 0 else soma_jogadores_time[sigla]["tov"]

    linhas_times = []
    for s in siglas_jogo:
        t = info_times[s]
        if t["pts"] == 0 or t["fga"] == 0:
            return None
        linhas_times.append({
            "GAME_ID": event_id,
            "GAME_DATE": game_date,
            "TEAM_ABBREVIATION": s,
            "IS_HOME": t["is_home"],
            "MIN": min_equipe,
            "PTS": t["pts"],
            "FGA": t["fga"],
            "FTA": t["fta"],
            "OREB": t["oreb"],
            "TOV": t["tov"],
        })

    return linhas_times, linhas_jogadores


class ModeloNBAESPN:
    def __init__(
        self,
        temporada="2026-27",
        inicio_temporada=date(2026, 10, 18),
        alpha_eficiencia=12.0,
        alpha_pace=15.0,
        taxa_decaimento=0.008,
        sigma_spread=12.5,
        sigma_total=17.5,
        limite_blowout=18.0,
    ):
        self.temporada = temporada
        self.inicio_temporada = inicio_temporada
        self.alpha_eficiencia = alpha_eficiencia
        self.alpha_pace = alpha_pace
        self.taxa_decaimento = taxa_decaimento
        self.sigma_spread = sigma_spread
        self.sigma_total = sigma_total
        self.limite_blowout = limite_blowout

        self.ratings_times = None
        self.dados_jogadores = []
        self.jogos_hoje = []
        self.media_ortg_liga = None
        self.media_pace_liga = None
        self.mando_quadra_ortg = None
        self.data_mais_recente = None
        self.total_jogos = 0

    def _fator_garbage_time(self, margens_abs):
        excesso = np.maximum(0.0, margens_abs - self.limite_blowout)
        return np.maximum(0.45, np.exp(-0.04 * excesso))

    def coletar_dados_espn(self):
        hoje_brt = datetime.now(timezone(timedelta(hours=-3))).date()
        datas = listar_datas_temporada(self.inicio_temporada, hoje_brt)
        print(f"1/3 Buscando calendário da temporada ({len(datas)} dias)...")

        eventos_finalizados = {}
        hoje_str = hoje_brt.strftime("%Y%m%d")

        with ThreadPoolExecutor(max_workers=6) as ex:
            futuros = {ex.submit(buscar_eventos_data, d): d for d in datas}
            for fut in as_completed(futuros):
                d = futuros[fut]
                fin, todos = fut.result()
                for ev in fin:
                    eventos_finalizados[ev["event_id"]] = ev
                if d == hoje_str:
                    self.jogos_hoje = todos

        lista_finalizados = list(eventos_finalizados.values())
        print(f"2/3 Baixando estatísticas de {len(lista_finalizados)} jogos finalizados...")

        linhas_times = []
        linhas_jogadores = []

        with ThreadPoolExecutor(max_workers=6) as ex:
            futuros = [ex.submit(buscar_boxscore_jogo, ev) for ev in lista_finalizados]
            for fut in as_completed(futuros):
                res = fut.result()
                if res:
                    lt, lj = res
                    linhas_times.extend(lt)
                    linhas_jogadores.extend(lj)

        print(f"3/3 Processando modelo Ridge e histórico de jogadores...")
        return pd.DataFrame(linhas_times), pd.DataFrame(linhas_jogadores)

    def treinar(self):
        df_t, df_p = self.coletar_dados_espn()
        if df_t.empty:
            raise RuntimeError("Nenhum jogo finalizado foi coletado da ESPN.")

        # --- Processamento de Times ---
        df_t["GAME_DATE"] = pd.to_datetime(df_t["GAME_DATE"])
        df_t["POSS_EST"] = df_t["FGA"] + 0.44 * df_t["FTA"] - df_t["OREB"] + df_t["TOV"]

        jogos = df_t.merge(df_t, on="GAME_ID", suffixes=("", "_OPP"))
        jogos = jogos[jogos["TEAM_ABBREVIATION"] != jogos["TEAM_ABBREVIATION_OPP"]].reset_index(drop=True)

        jogos["GAME_POSS"] = (jogos["POSS_EST"] + jogos["POSS_EST_OPP"]) / 2.0
        jogos["PACE_48"] = jogos["GAME_POSS"] * (240.0 / jogos["MIN"])
        jogos["ORTG"] = 100.0 * (jogos["PTS"] / jogos["GAME_POSS"])
        jogos["ABS_MARGIN"] = (jogos["PTS"] - jogos["PTS_OPP"]).abs()

        data_recente = jogos["GAME_DATE"].max()
        self.data_mais_recente = data_recente.strftime("%Y-%m-%d")

        dias_passados = (data_recente - jogos["GAME_DATE"]).dt.days.values
        pesos_finais = np.exp(-self.taxa_decaimento * dias_passados) * self._fator_garbage_time(jogos["ABS_MARGIN"].values)

        times = sorted(jogos["TEAM_ABBREVIATION"].unique())

        X_off = pd.get_dummies(jogos["TEAM_ABBREVIATION"], prefix="OFF", dtype=float)
        X_def = pd.get_dummies(jogos["TEAM_ABBREVIATION_OPP"], prefix="DEF", dtype=float)
        X_ef = pd.concat([X_off, X_def, jogos[["IS_HOME"]]], axis=1)

        ridge_ef = Ridge(alpha=self.alpha_eficiencia, fit_intercept=True)
        ridge_ef.fit(X_ef, jogos["ORTG"].values, sample_weight=pesos_finais)

        coefs_ef = pd.Series(ridge_ef.coef_, index=X_ef.columns)
        self.media_ortg_liga = float(ridge_ef.intercept_)
        self.mando_quadra_ortg = float(coefs_ef["IS_HOME"])

        jogos_unicos = jogos[jogos["IS_HOME"] == 1].reset_index(drop=True)
        self.total_jogos = len(jogos_unicos)
        dias_u = (data_recente - jogos_unicos["GAME_DATE"]).dt.days.values
        pesos_pace = np.exp(-self.taxa_decaimento * dias_u) * self._fator_garbage_time(jogos_unicos["ABS_MARGIN"].values)

        X_pace = pd.DataFrame(0.0, index=jogos_unicos.index, columns=times)
        for idx, row in jogos_unicos.iterrows():
            X_pace.at[idx, row["TEAM_ABBREVIATION"]] = 1.0
            X_pace.at[idx, row["TEAM_ABBREVIATION_OPP"]] = 1.0

        ridge_pace = Ridge(alpha=self.alpha_pace, fit_intercept=True)
        ridge_pace.fit(X_pace, jogos_unicos["PACE_48"].values, sample_weight=pesos_pace)

        coefs_pace = pd.Series(ridge_pace.coef_, index=times)
        self.media_pace_liga = float(ridge_pace.intercept_)

        tabela = []
        for t in times:
            off_val = float(coefs_ef.get(f"OFF_{t}", 0.0))
            def_val = float(coefs_ef.get(f"DEF_{t}", 0.0))
            pace_val = float(coefs_pace.get(t, 0.0))
            tabela.append({
                "team": t,
                "adj_off": round(off_val, 3),
                "adj_def": round(def_val, 3),
                "net_rtg": round(off_val - def_val, 3),
                "adj_pace": round(pace_val, 3),
            })

        self.ratings_times = pd.DataFrame(tabela).sort_values("net_rtg", ascending=False).reset_index(drop=True)

        # --- Processamento de Jogadores ---
        if not df_p.empty:
            df_p["GAME_DATE"] = pd.to_datetime(df_p["GAME_DATE"])
            df_p = df_p.sort_values("GAME_DATE").reset_index(drop=True)
            df_p["PRA"] = df_p["PTS"] + df_p["REB"] + df_p["AST"]
            data_rec_p = df_p["GAME_DATE"].max()

            jogadores = []
            for _, grupo in df_p.groupby("PLAYER_ID"):
                gp = len(grupo)
                min_avg = float(grupo["MIN"].mean())
                if gp < 3 or min_avg < 10.0:
                    continue

                dias = (data_rec_p - grupo["GAME_DATE"]).dt.days.values
                w = np.exp(-0.012 * dias)
                w_min = w * grupo["MIN"].values
                soma_w_min = w_min.sum()
                if soma_w_min <= 0:
                    continue

                pts_pm = float((w * grupo["PTS"].values).sum() / soma_w_min)
                reb_pm = float((w * grupo["REB"].values).sum() / soma_w_min)
                ast_pm = float((w * grupo["AST"].values).sum() / soma_w_min)
                fg3m_pm = float((w * grupo["FG3M"].values).sum() / soma_w_min)
                min_l10 = float(grupo.tail(10)["MIN"].mean())

                peso_amostra = gp / (gp + 5.0)
                mu_pts = min_avg * pts_pm
                mu_reb = min_avg * reb_pm
                mu_ast = min_avg * ast_pm
                mu_pra = mu_pts + mu_reb + mu_ast

                std_pts = peso_amostra * float(grupo["PTS"].std(ddof=1)) + (1 - peso_amostra) * max(3.5, np.sqrt(max(mu_pts, 1.0) * 2.3))
                std_reb = peso_amostra * float(grupo["REB"].std(ddof=1)) + (1 - peso_amostra) * max(1.5, np.sqrt(max(mu_reb, 0.5) * 1.4))
                std_ast = peso_amostra * float(grupo["AST"].std(ddof=1)) + (1 - peso_amostra) * max(1.3, np.sqrt(max(mu_ast, 0.5) * 1.4))
                std_pra = peso_amostra * float(grupo["PRA"].std(ddof=1)) + (1 - peso_amostra) * max(4.5, np.sqrt(max(mu_pra, 2.0) * 2.5))

                ultimos = grupo.tail(20)
                historico = [
                    {
                        "d": row["GAME_DATE"].strftime("%d/%m"),
                        "opp": str(row["OPP"]),
                        "home": int(row["IS_HOME"]),
                        "min": int(round(float(row["MIN"]))),
                        "pts": int(row["PTS"]),
                        "reb": int(row["REB"]),
                        "ast": int(row["AST"]),
                        "fg3m": int(row["FG3M"]),
                    }
                    for _, row in ultimos.iterrows()
                ]

                jogadores.append({
                    "name": str(grupo["PLAYER_NAME"].iloc[-1]),
                    "team": str(grupo["TEAM"].iloc[-1]),
                    "gp": int(gp),
                    "min_avg": round(min_avg, 1),
                    "min_l10": round(min_l10, 1),
                    "avg_pts": round(float(grupo["PTS"].mean()), 1),
                    "avg_reb": round(float(grupo["REB"].mean()), 1),
                    "avg_ast": round(float(grupo["AST"].mean()), 1),
                    "avg_fg3m": round(float(grupo["FG3M"].mean()), 1),
                    "avg_pra": round(float(grupo["PRA"].mean()), 1),
                    "pts_pm": round(pts_pm, 4),
                    "reb_pm": round(reb_pm, 4),
                    "ast_pm": round(ast_pm, 4),
                    "fg3m_pm": round(fg3m_pm, 4),
                    "std_pts": round(std_pts, 2),
                    "std_reb": round(std_reb, 2),
                    "std_ast": round(std_ast, 2),
                    "std_pra": round(std_pra, 2),
                    "historico": historico,
                })

            jogadores.sort(key=lambda x: x["min_avg"] * x["pts_pm"], reverse=True)
            self.dados_jogadores = jogadores

        print(f"Concluído: {self.total_jogos} jogos e {len(self.dados_jogadores)} jogadores processados.")

    def exportar_e_enviar_supabase(self, caminho="ratings_hoje.json"):
        payload = {
            "meta": {
                "temporada": self.temporada,
                "fonte": "ESPN",
                "atualizado_em": self.data_mais_recente,
                "gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "jogos_analisados": self.total_jogos,
                "jogadores_analisados": len(self.dados_jogadores),
                "filtro_garbage_time": True,
            },
            "parametros": {
                "media_ortg_liga": round(self.media_ortg_liga, 3),
                "media_pace_liga": round(self.media_pace_liga, 3),
                "mando_quadra_ortg": round(self.mando_quadra_ortg, 3),
                "sigma_spread": self.sigma_spread,
                "sigma_total": self.sigma_total,
            },
            "times": self.ratings_times.to_dict(orient="records"),
            "jogadores": self.dados_jogadores,
            "jogos_hoje": self.jogos_hoje,
        }

        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Arquivo '{caminho}' salvo localmente.")

        sb_url = os.getenv("SUPABASE_URL")
        sb_key = os.getenv("SUPABASE_SERVICE_KEY")
        if sb_url and sb_key:
            endpoint = f"{sb_url.rstrip('/')}/rest/v1/nba_ratings_snapshots?on_conflict=temporada"
            headers = {
                "apikey": sb_key,
                "Authorization": f"Bearer {sb_key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            }
            body = {
                "temporada": self.temporada,
                "payload": payload,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            resp = requests.post(endpoint, headers=headers, json=body, timeout=30)
            resp.raise_for_status()
            print("Sucesso! Dados enviados para o Supabase.")
        else:
            print("Aviso: variáveis SUPABASE_URL / SUPABASE_SERVICE_KEY não configuradas.")


if __name__ == "__main__":
    modelo = ModeloNBAESPN(temporada="2026-27")
    modelo.treinar()
    modelo.exportar_e_enviar_supabase("ratings_hoje.json")
