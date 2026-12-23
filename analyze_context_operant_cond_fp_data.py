# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 14:10:20 2026

@author: Stephen
"""

# %% imports

import init
import pandas as pd
import pyutils.utils as utils
from sys_neuro_tools import plot_utils, fp_utils
import plot_style
from hankslab_db import db_access
from hankslab_db import contextoperantcond_db as db
import beh_analysis_helpers as bah
import fp_analysis_helpers as fpah
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sb
import copy
import os.path as path
import pickle
import time
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import curve_fit
from collections import Counter
from sklearn.decomposition import FastICA, PCA
from sklearn.cluster import KMeans
import statsmodels.api as sm
import statsmodels.stats.multitest as smm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator, NullFormatter
import warnings
import sklearn
from collections import Counter

Align = fpah.Alignment

# save figures to the plots folder next to the code
fpah.figure_base_path = path.join(path.dirname(init.parent_dir), 'plots')

# %% Load Data

reload = False
for_debug = True

# used for saving plots
beh_name = 'Context Operant Cond'

# a single task, keyed the same way as Tanner's two so the stacking and plotting code keeps working
tasks = ['opcond']
beh_names = {'opcond': beh_name}

sess_ids = db_access.get_fp_data_sess_ids(protocol='ContextOperantCond', stage_num=1)
subj_ids = np.unique(list(sess_ids.keys()))

loc_db = db.LocalDB_ContextOperantCond()

sess_data = loc_db.get_behavior_data(utils.flatten(sess_ids), reload=reload)

implant_info = db_access.get_fp_implant_info(subj_ids)

# determine timing information between trials
if not for_debug:
    all_trial_start_ts = db_access.get_fp_trial_start_ts(utils.flatten(sess_ids))

    # calculate lick duration
    bah.calc_lick_duration(sess_data, all_trial_start_ts)

    # calculate licking duration bins by outcome
    n_bins = 4
    rew_sel = sess_data['rewarded'] == True

    quantiles = np.nanquantile(sess_data.loc[rew_sel,'lick_dur'], np.linspace(1/n_bins, 1, n_bins-1, endpoint=False))
    dur_bins = np.unique(np.r_[np.floor(np.min(sess_data.loc[rew_sel,'lick_dur'])), quantiles, np.ceil(np.max(sess_data.loc[rew_sel,'lick_dur']))])
    dur_bin_labels = ['{:.1f}-{:.1f}s'.format(dur_bins[i], dur_bins[i+1]) for i in range(len(dur_bins)-1)]

    sess_data['rew_lick_dur_bin'] = pd.cut(sess_data['lick_dur'], bins=dur_bins, labels=dur_bin_labels, include_lowest=True)

    quantiles = np.nanquantile(sess_data.loc[~rew_sel,'lick_dur'], np.linspace(1/n_bins, 1, n_bins-1, endpoint=False))
    dur_bins = np.unique(np.r_[np.floor(np.min(sess_data.loc[~rew_sel,'lick_dur'])), quantiles, np.ceil(np.max(sess_data.loc[~rew_sel,'lick_dur']))])
    dur_bin_labels = ['{:.1f}-{:.1f}s'.format(dur_bins[i], dur_bins[i+1]) for i in range(len(dur_bins)-1)]

    sess_data['unrew_lick_dur_bin'] = pd.cut(sess_data['lick_dur'], bins=dur_bins, labels=dur_bin_labels, include_lowest=True)

# %% Save raw behavior data snapshot

save_raw = False
raw_data_path = path.join(loc_db.data_dir, 'context_opcond_raw_sess_data.pkl')

if save_raw:
    raw_sess_data = db_access.get_session_data(utils.flatten(sess_ids))
    raw_sess_data.to_pickle(raw_data_path)
elif path.exists(raw_data_path):
    raw_sess_data = pd.read_pickle(raw_data_path)

# %% Declare common functions and settings

all_regions = ['PL', 'NAc', 'DMS', 'DLS', 'TS']
region_colors = {'PL': '#BB6ED8', 'NAc': '#47BBBF', 'DMS': '#53C43B', 'DLS': '#E87A2C', 'TS': '#E6B900'}

plot_beh_names = {'opcond': beh_name, 'all': 'All Tasks'}

source_types = ['raw', 'filt']
source_type_labels = {'raw': 'True Signals', 'filt': 'Deconvolved Signals'}

tilt_t = False
traditional_fit = True
baseline_iso_fit = False
baseline_band_iso_fit = True
band_iso_fit = False

def sort_subj_regions(subj_regions):
    return fpah.sort_subj_regions(subj_regions, all_regions)

def get_subj_region_mapping(subj_regions):
    return {r: [k for k in all_regions if k in r][0] for r in subj_regions}

def get_gen_reg_subj_regions(subj_regions):
    return {r: [k for k in subj_regions if r in k] for r in all_regions}

def get_subj_regions(subj_id):
    subj_regions = list(implant_info[subj_id].keys())

    if subj_id in fpah.__region_ignore:
        subj_regions = [r for r in subj_regions if r not in fpah.__region_ignore[subj_id]]

    return sort_subj_regions(subj_regions)

def get_region_pairs(subj_regions):
    return [(region_i, region_j) for i, region_i in enumerate(subj_regions) for region_j in subj_regions[i+1:]]

# %% Session and trial counts

# tone labels ordered by delay, with the no response tone last
tone_order = ['2.0 s', '4.5 s', '9.5 s', 'no response']
cued_tone_order = tone_order[:-1]

def save_table(df, filename):
    table_path = path.join(fpah.get_base_figure_save_path(), beh_name, 'all', filename)
    utils.check_make_dir(table_path)
    df.to_csv(table_path)

# count only reward epoch trials, not the no-reward epoch rows
rew_data = sess_data[sess_data['response_block'] == True]

sess_trial_counts_subj = rew_data.groupby('subjid')['sessid'].agg(['nunique', 'count'])
sess_trial_counts_total = sess_trial_counts_subj.agg(['sum', 'mean', 'std'])

# trials of each tone for each subject
tone_counts_subj = pd.crosstab(rew_data['subjid'], rew_data['tone_label'])[tone_order]

# number of epochs of each type in each session
epoch_counts_sess = pd.crosstab([sess_data['subjid'], sess_data['sessid']], sess_data['response_block'],
                                values=sess_data['epoch_num'], aggfunc='nunique')
epoch_counts_sess.columns = ['no_reward_epochs', 'reward_epochs']
epoch_counts_subj = epoch_counts_sess.groupby('subjid').mean()

counts_summary = pd.concat([sess_trial_counts_subj.rename(columns={'nunique': 'n_sess', 'count': 'n_trials'}),
                            tone_counts_subj.add_prefix('n_trials '),
                            epoch_counts_subj.add_prefix('mean ')], axis=1)
save_table(counts_summary, 'session_trial_counts.csv')

# %% Hit, violation and miss rates by tone

# only the tones with a response cue have an outcome
cued_data = rew_data[rew_data['tone_label'].isin(cued_tone_order)].copy()

# split violations into those before the response cue and those at the wrong port after it
cued_data['outcome_detail'] = np.where(cued_data['outcome_type'] == 'viol', cued_data['viol_type'], cued_data['outcome_type'])
outcome_details = ['hit', 'premature', 'wrong port', 'miss']

# fraction of trials with each outcome for each subject and tone
outcome_rates = pd.crosstab([cued_data['subjid'], cued_data['tone_label']], cued_data['outcome_detail'], normalize='index')
outcome_rates = outcome_rates.reindex(columns=outcome_details, fill_value=0)
outcome_rates['n_trials'] = cued_data.groupby(['subjid', 'tone_label']).size()
save_table(outcome_rates, 'outcome_rates_by_tone.csv')

x = np.arange(len(cued_tone_order))

fig, axs = plt.subplots(1, len(outcome_details), layout='constrained', figsize=(len(outcome_details)*3, 3.5), sharey=True)
fig.suptitle('Outcome Rates by Tone')

for ax, outcome in zip(axs, outcome_details):
    subj_rates = outcome_rates[outcome].unstack('tone_label')[cued_tone_order]

    for subj in subj_rates.index:
        ax.plot(x, subj_rates.loc[subj], color='gray', alpha=0.5, marker='o', ms=3, lw=1)

    plot_utils.plot_shaded_error(x, subj_rates.mean(), y_err=subj_rates.sem(), ax=ax, color='k')
    ax.set_xticks(x, cued_tone_order)
    ax.set_xlabel('Tone Duration')
    ax.set_title(outcome.title())

axs[0].set_ylabel('Fraction of Trials')

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'outcome_rates_by_tone'))
plt.show()

# %% Side port pokes during the tone

def get_poke_times(peh, port):
    # times of the poke ins for a port, empty if there are none
    times = peh['Events'].get(port, None)
    return np.array([]) if times is None else np.atleast_1d(np.array(times, dtype=float))

def get_first_tone_poke_latency(row, ports):
    # latency of the first poke in after tone onset up to tone offset
    poke_ins = np.concatenate([get_poke_times(row['parsed_events'], port) for port in ports])
    poke_ins = poke_ins[(poke_ins >= row['tone_start_time']) & (poke_ins <= row['tone_end_time'])]
    return poke_ins.min() - row['tone_start_time'] if len(poke_ins) > 0 else np.nan

tone_pokes = rew_data[['subjid', 'sessid', 'tone_label', 'tone_start_time', 'tone_end_time', 'outcome_type', 'viol_type', 'parsed_events']].copy()
tone_pokes['side_poke_lat'] = tone_pokes.apply(get_first_tone_poke_latency, axis=1, ports=['Port1In', 'Port3In'])
tone_pokes['port2_poke_lat'] = tone_pokes.apply(get_first_tone_poke_latency, axis=1, ports=['Port2In'])
tone_pokes['side_poke'] = tone_pokes['side_poke_lat'].notna()
tone_pokes['port2_poke'] = tone_pokes['port2_poke_lat'].notna()
tone_pokes['premature'] = tone_pokes['viol_type'] == 'premature'

# fraction of trials with a poke during the tone for each subject and tone
tone_poke_rates = tone_pokes.groupby(['subjid', 'tone_label'])[['side_poke', 'port2_poke', 'premature']].mean()
tone_poke_rates['n_trials'] = tone_pokes.groupby(['subjid', 'tone_label']).size()
save_table(tone_poke_rates, 'tone_poke_rates.csv')

x = np.arange(len(tone_order))

fig, axs = plt.subplots(1, 2, layout='constrained', figsize=(7, 3.5), sharey=True)
fig.suptitle('Early Pokes During the Tone')

for ax, (col, title) in zip(axs, [('side_poke', 'Side Ports'), ('port2_poke', 'Port 2')]):
    subj_rates = tone_poke_rates[col].unstack('tone_label')[tone_order]

    for subj in subj_rates.index:
        ax.plot(x, subj_rates.loc[subj], color='gray', alpha=0.5, marker='o', ms=3, lw=1)

    plot_utils.plot_shaded_error(x, subj_rates.mean(), y_err=subj_rates.sem(), ax=ax, color='k')
    ax.set_xticks(x, tone_order)
    ax.set_xlabel('Tone')
    ax.set_title(title)

axs[0].set_ylabel('Fraction of Trials with an Early Poke')

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'tone_poke_rates'))
plt.show()

# cumulative distribution of the first side port poke latency during the tone, all subjects
fig, ax = plt.subplots(layout='constrained', figsize=(4.5, 3.5))

for tone in tone_order:
    lats = np.sort(tone_pokes.loc[(tone_pokes['tone_label'] == tone) & tone_pokes['side_poke'], 'side_poke_lat'])
    ax.step(lats, np.arange(1, len(lats)+1)/len(lats), where='post', label='{} (n={})'.format(tone, len(lats)))

ax.set_xlabel('Early Poke Latency from Tone Onset (s)')
ax.set_ylabel('Cumulative Fraction of Early Pokes')
ax.set_title('Early Poke Latency During the Tone')
ax.legend()

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'tone_poke_latency_cdf'))
plt.show()

# %% Early response timing during the tone

bin_size = 0.5

# tone duration for each tone
tone_durs = rew_data.groupby('tone_label')['tone_dur'].max()

def get_tone_bin_edges(dur):
    return np.arange(0, np.ceil(dur/bin_size)*bin_size + 1e-9, bin_size)

# first poke counts and trials that reached each time bin for each subject and tone
bin_rows = []

for (subj, tone), tone_df in tone_pokes.groupby(['subjid', 'tone_label']):
    lats = tone_df['side_poke_lat'].values
    edges = get_tone_bin_edges(tone_durs[tone])

    n_pokes, _ = np.histogram(lats[~np.isnan(lats)], bins=edges)
    # trials with no poke before the bin start, since a poke ends the trial
    n_reached = np.array([np.sum(np.isnan(lats) | (lats >= start)) for start in edges[:-1]])

    bin_rows.append(pd.DataFrame({'subjid': subj, 'tone_label': tone, 'bin_start': edges[:-1],
                                  'n_pokes': n_pokes, 'n_reached': n_reached}))

tone_poke_bins = pd.concat(bin_rows, ignore_index=True)
tone_poke_bins['rate'] = tone_poke_bins['n_pokes']/tone_poke_bins['n_reached']
save_table(tone_poke_bins.set_index(['subjid', 'tone_label', 'bin_start']), 'tone_poke_rate_by_time.csv')

# histogram of the first side port poke latency during the tone, all subjects
fig, axs = plt.subplots(1, len(tone_order), layout='constrained', figsize=(len(tone_order)*3, 3.5), sharey=True)
fig.suptitle('Early Poke Latency During the Tone')

for ax, tone in zip(axs, tone_order):
    tone_counts = tone_poke_bins[tone_poke_bins['tone_label'] == tone].groupby('bin_start')['n_pokes'].sum()
    ax.bar(tone_counts.index, tone_counts.values, width=bin_size, align='edge', color='gray', edgecolor='k')
    ax.set_xlabel('Time from Tone Onset (s)')
    ax.set_title('{} (n={})'.format(tone, tone_counts.sum()))

axs[0].set_ylabel('Number of Trials with an Early Poke')

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'tone_poke_latency_hist'))
plt.show()

# early poke rate in each time bin, the fraction of trials that reached the bin with a first poke in it
rate_ylabel = 'Early Poke Rate\n(fraction of trials that reached the bin)'

# one panel per tone, mean across subjects
fig, axs = plt.subplots(1, len(tone_order), layout='constrained', figsize=(len(tone_order)*3, 3.5), sharey=True)
fig.suptitle('Early Poke Rate During the Tone ({} s bins)'.format(bin_size))

for ax, tone in zip(axs, tone_order):
    subj_rates = tone_poke_bins[tone_poke_bins['tone_label'] == tone].pivot(index='subjid', columns='bin_start', values='rate')
    bin_centers = subj_rates.columns.values + bin_size/2

    ax.bar(bin_centers, subj_rates.mean().values, width=bin_size, color='gray', edgecolor='k')
    ax.set_xlabel('Time from Tone Onset (s)')
    ax.set_title(tone)

axs[0].set_ylabel(rate_ylabel)

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'tone_poke_rate_by_time'))
plt.show()

# same rates with the tones overlaid
fig, ax = plt.subplots(layout='constrained', figsize=(5, 3.5))

for i, tone in enumerate(tone_order):
    subj_rates = tone_poke_bins[tone_poke_bins['tone_label'] == tone].pivot(index='subjid', columns='bin_start', values='rate')
    plot_utils.plot_shaded_error(subj_rates.columns.values + bin_size/2, subj_rates.mean().values, y_err=subj_rates.sem().values,
                                 ax=ax, color='C{}'.format(i), label=tone)

ax.set_xlabel('Time from Tone Onset (s)')
ax.set_ylabel(rate_ylabel)
ax.set_title('Early Poke Rate During the Tone ({} s bins)'.format(bin_size))
ax.legend()

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'tone_poke_rate_by_time_overlay'))
plt.show()

# %% Side port pokes after the tone on no-response trials

# the no-response trial ends at tone end, so later pokes are in the next trial's events
# offset them by the time between trial starts, which needs the trial start timestamps (for_debug = False)
post_windows = {'delay': (0, 0.5), 'response window': (0.5, 4.5), 'late': (4.5, 8.5)}

if for_debug:
    print('set for_debug = False in Load Data to get the trial start timestamps')
else:
    post_rows = []

    for sess_id, sess_df in sess_data.groupby('sessid'):
        sess_df = sess_df.reset_index(drop=True)
        trial_start_ts = all_trial_start_ts[sess_id]

        for i in range(len(sess_df)-1):
            trial = sess_df.iloc[i]
            next_trial = sess_df.iloc[i+1]

            # the next trial has to be a trial in the reward epoch to have its poke ins relative to the same session clock
            if trial['tone_label'] != 'no response' or not next_trial['response_block']:
                continue

            trial_start_dt = trial_start_ts[i+1] - trial_start_ts[i]

            # side port poke ins after the tone ends, relative to tone end
            poke_ins = np.concatenate([get_poke_times(trial['parsed_events'], port) for port in ['Port1In', 'Port3In']] +
                                      [trial_start_dt + get_poke_times(next_trial['parsed_events'], port) for port in ['Port1In', 'Port3In']])
            poke_ins = np.sort(poke_ins[poke_ins >= trial['tone_end_time']]) - trial['tone_end_time']

            row = {'subjid': trial['subjid'], 'sessid': sess_id, 'first_poke_lat': poke_ins[0] if len(poke_ins) > 0 else np.nan}
            for window, (start, stop) in post_windows.items():
                row[window] = np.any((poke_ins >= start) & (poke_ins < stop))
            post_rows.append(row)

    post_tone_pokes = pd.DataFrame(post_rows)

    # fraction of no-response trials with a poke in each window after the tone for each subject
    post_tone_rates = post_tone_pokes.groupby('subjid')[list(post_windows.keys())].mean()
    post_tone_rates['n_trials'] = post_tone_pokes.groupby('subjid').size()
    save_table(post_tone_rates, 'no_response_post_tone_pokes.csv')

    x = np.arange(len(post_windows))

    fig, ax = plt.subplots(layout='constrained', figsize=(4.5, 3.5))

    for subj in post_tone_rates.index:
        ax.plot(x, post_tone_rates.loc[subj, list(post_windows.keys())], color='gray', alpha=0.5, marker='o', ms=3, lw=1)

    plot_utils.plot_shaded_error(x, post_tone_rates[list(post_windows.keys())].mean(), y_err=post_tone_rates[list(post_windows.keys())].sem(), ax=ax, color='k')
    ax.set_xticks(x, ['{} ({}-{} s)'.format(w, s, e) for w, (s, e) in post_windows.items()], rotation=20, ha='right')
    ax.set_ylabel('Fraction of Trials with a Poke')
    ax.set_title('Side Port Pokes After the No-Response Tone')

    fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'no_response_post_tone_pokes'))
    plt.show()

# %% No-reward epoch lengths

nr_data = sess_data[sess_data['response_block'] == False].copy()

# session number within each subject
sess_data['sess_num'] = sess_data.groupby('subjid')['sessid'].rank(method='dense').astype(int)
nr_data['sess_num'] = sess_data.loc[nr_data.index, 'sess_num']

# an epoch can have a cue row and a delay row, so add up the rows in each epoch
epoch_len = (nr_data.groupby(['subjid', 'sessid', 'sess_num', 'epoch_num'])['trial_length']
             .agg(['sum', 'size']).rename(columns={'sum': 'length', 'size': 'n_rows'}).reset_index())

# the last epoch of a session is cut off when the session ends
last_epochs = sess_data.groupby('sessid')['epoch_num'].max()
epoch_len['last_epoch'] = epoch_len['epoch_num'] == epoch_len['sessid'].map(last_epochs)

epoch_len_summary = epoch_len[~epoch_len['last_epoch']].groupby('sess_num')['length'].describe()
save_table(epoch_len_summary, 'no_reward_epoch_lengths.csv')

fig, ax = plt.subplots(layout='constrained', figsize=(4.5, 3.5))
ax.hist(epoch_len.loc[~epoch_len['last_epoch'], 'length'], bins=np.arange(0, 420, 20), color='gray')
ax.set_xlabel('No-Reward Epoch Length (s)')
ax.set_ylabel('Number of Epochs')
ax.set_title('No-Reward Epoch Lengths')

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'no_reward_epoch_lengths'))
plt.show()

# %% Reaction time by tone

# the reaction time is from the response cue to the response
resp_data = cued_data[cued_data['RT'].notna()]

# median reaction time for each subject, tone and outcome
rt_summary = resp_data.groupby(['subjid', 'tone_label', 'outcome_detail'])['RT'].agg(['median', 'size'])
save_table(rt_summary, 'reaction_time_by_tone.csv')

x = np.arange(len(cued_tone_order))
rt_outcomes = ['hit', 'wrong port']

fig, axs = plt.subplots(1, len(rt_outcomes), layout='constrained', figsize=(len(rt_outcomes)*3, 3.5), sharey=True)
fig.suptitle('Reaction Time by Tone')

for ax, outcome in zip(axs, rt_outcomes):
    subj_rts = rt_summary.xs(outcome, level='outcome_detail')['median'].unstack('tone_label').reindex(columns=cued_tone_order)

    for subj in subj_rts.index:
        ax.plot(x, subj_rts.loc[subj], color='gray', alpha=0.5, marker='o', ms=3, lw=1)

    plot_utils.plot_shaded_error(x, subj_rts.mean(), y_err=subj_rts.sem(), ax=ax, color='k')
    ax.set_xticks(x, cued_tone_order)
    ax.set_xlabel('Tone Duration')
    ax.set_title(outcome.title())

axs[0].set_ylabel('Median Reaction Time (s)')

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'reaction_time_by_tone'))
plt.show()

# reaction time distributions of hits and wrong port pokes by tone, all subjects pooled
rt_bins = np.arange(0, 4.1, 0.1)

fig, axs = plt.subplots(1, len(cued_tone_order), layout='constrained', figsize=(len(cued_tone_order)*3, 3), sharey=True)
fig.suptitle('Reaction Time Distributions by Tone')

for ax, tone in zip(axs, cued_tone_order):
    for outcome in rt_outcomes:
        rts = resp_data.loc[(resp_data['tone_label'] == tone) & (resp_data['outcome_detail'] == outcome), 'RT']
        ax.hist(rts, bins=rt_bins, density=True, histtype='step', lw=1.5, label='{} (n={})'.format(outcome.title(), len(rts)))

    ax.set_title(tone)
    ax.set_xlabel('Reaction Time (s)')

axs[0].set_ylabel('Density')
axs[0].legend()

fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, 'all', 'reaction_time_dist_by_tone'))
plt.show()

# %% Preprocess photometry data and save preprocessing plots

reload = False
reprocess = False
save_processed_data = True
save_process_plots = True
show_process_plots = False

# preprocess the signals for each session
for subj_id in subj_ids:
    for sess_id in sess_ids[subj_id]:
        if sess_id in fpah.__sess_ignore:
            continue

        fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                       baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t, reload=reload, reprocess=reprocess)

        if save_process_plots or show_process_plots:
            fp_data = fp_data[subj_id][sess_id]

            fig = fpah.view_processed_signals(fp_data['processed_signals'], fp_data['time'], plot_traditional=traditional_fit,
                                              plot_baseline=baseline_iso_fit, plot_fband=band_iso_fit, plot_baseline_fband=baseline_band_iso_fit,
                                              title='Full Signals - Subject {}, Session {}'.format(subj_id, sess_id),
                                              region_order=all_regions)
            if save_process_plots:
                fpah.save_fig(fig, fpah.get_figure_save_path(beh_name, subj_id, 'sess_{}'.format(sess_id)))

            if show_process_plots:
                plt.show()
            else:
                plt.close(fig)

# %% Stack event-aligned photometry data

recalculate = False
recalculate_norm_tasks = [] # 'opcond'

dec = 1

reprocess_sess_ids = []
reprocess_subj_ids = []

signal_types = ['z_dff_iso_baseline_fband'] # 'dff_iso_baseline',

alignments = [Align.context_cue, Align.tone, Align.tone_end, Align.cue, Align.resp, Align.reward, Align.cue_reward]

default_xlims = {'PL': [-3,5], 'NAc': [-2,4], 'DMS': [-1,2], 'DLS': [-1,2], 'TS': [-1,2]}
xlims = {align: copy.deepcopy(default_xlims) for align in alignments}
xlims[Align.reward]['PL'] = [-3,15]
# whole context cue, which lasts 5 s
xlims[Align.context_cue] = {'PL': [-3,10], 'NAc': [-2,8], 'DMS': [-1,8], 'DLS': [-1,8], 'TS': [-1,8]}
# 2 s before tone start in every region
xlims[Align.tone] = {'PL': [-3,5], 'NAc': [-2,4], 'DMS': [-2,2], 'DLS': [-2,2], 'TS': [-2,2]}

# minimum interval between task events
min_dt = 0.1
# time before the response cue and after the outcome, tone end is 0.5 s before the cue
pre_cue_dt = 1
post_outcome_dt = 2

filename = 'context_opcond_data'

save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        aligned_signals = saved_data['aligned_signals']
        aligned_time = saved_data['aligned_time']
        aligned_metadata = saved_data['metadata']

        recalculate_regions = aligned_metadata['xlims'] != xlims

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    aligned_signals = {task: {subjid: {} for subjid in subj_ids}
                       for task in tasks}
    aligned_time = {task: {'events': {}, 't': {}} for task in tasks}

# get dt
tmp_subj = list(sess_ids.keys())[0]
tmp_sess = sess_ids[tmp_subj][0]
dt = loc_db.get_sess_fp_data([tmp_sess])['fp_data'][tmp_subj][tmp_sess]['dec_info']['decimated_dt']*dec

# Build signal matrices aligned to alignment points
for task in tasks:

    # median time intervals across all subjects to determine size of time normalized signals
    cue_resp_dt = sess_data['response_time'] - sess_data['response_cue_start_time']
    resp_outcome_dt = sess_data['reward_time'] - sess_data['response_time']

    med_resp_dt = np.median(cue_resp_dt[cue_resp_dt > 0])
    med_outcome_dt = np.median(resp_outcome_dt[resp_outcome_dt > 0])

    min_norm_bins = np.ceil(min_dt/dt)
    n_pre_cue_bins = max(np.ceil(pre_cue_dt/dt), min_norm_bins)
    n_cue_resp_bins = max(np.ceil(med_resp_dt/dt), min_norm_bins)
    n_resp_outcome_bins = max(np.ceil(med_outcome_dt/dt), min_norm_bins)
    n_post_outcome_bins = max(np.ceil(post_outcome_dt/dt), min_norm_bins)

    # persist median bin numbers for plotting
    aligned_time[task]['events'][Align.cue_reward] = {'tone_end': n_pre_cue_bins - np.round(0.5/dt),
                                                      'cue': n_pre_cue_bins,
                                                      'response': n_pre_cue_bins+n_cue_resp_bins,
                                                      'outcome': n_pre_cue_bins+n_cue_resp_bins+n_resp_outcome_bins}

    aligned_time[task]['t'] = {align: {} for align in alignments}
    for align in alignments:
        for region in default_xlims.keys():
            if align == Align.cue_reward:
                aligned_time[task]['t'][align][region] = np.arange(0, n_pre_cue_bins+n_cue_resp_bins+n_resp_outcome_bins+n_post_outcome_bins, 1)
            else:
                aligned_time[task]['t'][align][region] = np.arange(xlims[align][region][0], xlims[align][region][1]+dt, dt)

    for subj_id in subj_ids:
        if not subj_id in aligned_signals[task]:
            aligned_signals[task][subj_id] = {}

        for sess_id in sess_ids[subj_id]:
            if sess_id in fpah.__sess_ignore:
                continue

            if (sess_id in aligned_signals[task][subj_id] and not sess_id in reprocess_sess_ids and
                not task in recalculate_norm_tasks and not subj_id in reprocess_subj_ids):

                continue
            else:
                aligned_signals[task][subj_id][sess_id] = {}

            fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                           baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t)
            fp_data = fp_data[subj_id][sess_id]

            start = time.perf_counter()

            trial_data = sess_data[sess_data['sessid'] == sess_id]

            trial_start_ts = fp_data['trial_start_ts'][:-1]
            context_cue_ts = trial_start_ts + trial_data['context_cue_start_time']
            tone_ts = trial_start_ts + trial_data['tone_start_time']
            tone_end_ts = trial_start_ts + trial_data['tone_end_time']
            cue_ts = trial_start_ts + trial_data['response_cue_start_time']
            resp_ts = trial_start_ts + trial_data['response_time']
            reward_ts = trial_start_ts + trial_data['reward_time']

            for signal_type in signal_types:

                if not signal_type in aligned_signals[task][subj_id][sess_id]:
                    aligned_signals[task][subj_id][sess_id][signal_type] = {}

                for align in alignments:

                    norm_align = align in [Align.cue_reward]

                    if align in aligned_signals[task][subj_id][sess_id][signal_type] and not (task in recalculate_norm_tasks and norm_align):
                        continue
                    else:
                        aligned_signals[task][subj_id][sess_id][signal_type][align] = {}

                    for region in fp_data['processed_signals'].keys():

                        if region in aligned_signals[task][subj_id][sess_id][signal_type][align]:
                            continue

                        signal, ts = fp_utils.decimate(fp_data['processed_signals'][region][signal_type], fp_data['time'], dec)

                        if align == Align.cue_reward:
                            pre_cue = fp_utils.build_time_norm_signal_matrix(signal, ts, cue_ts-pre_cue_dt, cue_ts, n_pre_cue_bins)
                            cue_resp = fp_utils.build_time_norm_signal_matrix(signal, ts, cue_ts, resp_ts, n_cue_resp_bins)
                            resp_outcome = fp_utils.build_time_norm_signal_matrix(signal, ts, resp_ts, reward_ts, n_resp_outcome_bins)
                            post_outcome = fp_utils.build_time_norm_signal_matrix(signal, ts, reward_ts, reward_ts+post_outcome_dt, n_post_outcome_bins)

                            aligned_signals[task][subj_id][sess_id][signal_type][align][region] = np.hstack([pre_cue, cue_resp, resp_outcome, post_outcome])
                            continue

                        match align:
                            case Align.context_cue:
                                align_ts = context_cue_ts

                            case Align.tone:
                                align_ts = tone_ts

                            case Align.tone_end:
                                align_ts = tone_end_ts

                            case Align.cue:
                                align_ts = cue_ts

                            case Align.resp:
                                align_ts = resp_ts

                            case Align.reward:
                                align_ts = reward_ts

                        reg_key = [k for k in xlims[align].keys() if k in region][0]
                        lims = xlims[align][reg_key]

                        mat, _ = fp_utils.build_signal_matrix(signal, ts, align_ts, -lims[0], lims[1], mask_lims=None)
                        aligned_signals[task][subj_id][sess_id][signal_type][align][region] = mat

            print('Stacked FP data for subject {} session {} in {:.1f} s'.format(subj_id, sess_id, time.perf_counter()-start))

            with open(save_path, 'wb') as f:
                pickle.dump({'aligned_signals': aligned_signals,
                             'aligned_time': aligned_time,
                             'metadata': {'signal_types': signal_types,
                                          'xlims': xlims}}, f)


# %% Construct selection vectors for various trial groupings

align_trial_selections = {task: {subjid: {} for subjid in subj_ids} for task in tasks}

for task in tasks:
    for subj_id in subj_ids:

        subj_regions = get_subj_regions(subj_id)

        for sess_id in sess_ids[subj_id]:
            if not sess_id in align_trial_selections[task][subj_id]:
                align_trial_selections[task][subj_id][sess_id] = {}

            trial_data = sess_data[sess_data['sessid'] == sess_id]

            # create various trial selection criteria
            response = trial_data['response_time'].notna().to_numpy()
            tone_heard_sel = trial_data['tone_start_time'].notna().to_numpy()
            # tone played to the end, premature pokes during the tone cut it short
            tone_end_sel = tone_heard_sel & ~(trial_data['response_time'] < trial_data['tone_end_time']).to_numpy()
            cue_sel = trial_data['response_cue_start_time'].notna().to_numpy()
            reward_sel = trial_data['reward_time'].notna().to_numpy()
            # response cue, response and outcome in order, premature trials have no response cue
            norm_cue_reward_sel = cue_sel & ((trial_data['response_time'] > trial_data['response_cue_start_time']) &
                                             (trial_data['reward_time'] > trial_data['response_time'])).to_numpy()
            context_cue_sel = trial_data['context_cue_start_time'].notna().to_numpy()

            # context cue into (reward epochs are even) or out of the reward context
            into_reward = context_cue_sel & (trial_data['epoch_num'] % 2 == 0).to_numpy()
            out_of_reward = context_cue_sel & (trial_data['epoch_num'] % 2 == 1).to_numpy()

            tone_sels = {'tone_{}'.format(k): (trial_data['tone_label'] == l).to_numpy()
                         for k, l in [('2.0', '2.0 s'), ('4.5', '4.5 s'), ('9.5', '9.5 s'), ('no_resp', 'no response')]}

            hit = (trial_data['hit'] == True).to_numpy()
            viol = (trial_data['viol'] == True).to_numpy()
            miss = (trial_data['miss'] == True).to_numpy()
            premature = (trial_data['viol_type'] == 'premature').to_numpy()
            wrong_port = (trial_data['viol_type'] == 'wrong port').to_numpy()
            rewarded = hit
            unrewarded = premature | wrong_port

            # side port that was poked, wrong port pokes are opposite the lit port since choice is wrong on 2 of them
            other_port = trial_data['response_port'].map({'left': 'right', 'right': 'left'})
            resp_side = trial_data['choice'].where(~wrong_port, other_port)

            # response cue side compared to the previous trial in the same epoch, both with a response cue shown
            cue_side = trial_data['response_port'].where(trial_data['response_cue_start_time'].notna())
            prev_cue_side = cue_side.groupby(trial_data['epoch_num']).shift(1)
            same_side = ((cue_side == prev_cue_side) & cue_side.notna()).to_numpy()
            diff_side = ((cue_side != prev_cue_side) & cue_side.notna() & prev_cue_side.notna()).to_numpy()

            # outcome of the previous trial in the same epoch, misses and no response tones count as unrewarded
            reward_trial = trial_data['response_block'].to_numpy()
            prev_outcome = trial_data['rewarded'].groupby(trial_data['epoch_num']).shift(1)
            prev_rewarded = reward_trial & (prev_outcome == True).to_numpy()
            prev_unrewarded = reward_trial & (prev_outcome == False).to_numpy()

            # tone of the previous trial in the same epoch, the no response tone counts as a tone
            prev_tone = trial_data['tone_label'].groupby(trial_data['epoch_num']).shift(1)
            has_prev_tone = reward_trial & prev_tone.notna().to_numpy()
            prev_tone_same = has_prev_tone & (trial_data['tone_label'] == prev_tone).to_numpy()
            prev_tone_diff = has_prev_tone & (trial_data['tone_label'] != prev_tone).to_numpy()

            for region in subj_regions:
                if not region in align_trial_selections[task][subj_id][sess_id]:
                    align_trial_selections[task][subj_id][sess_id][region] = {}

                # get all trial selection vectors for different trial groupings
                align_trial_selections[task][subj_id][sess_id][region]['all'] = np.full_like(response, True)
                align_trial_selections[task][subj_id][sess_id][region]['response'] = response
                align_trial_selections[task][subj_id][sess_id][region]['tone_heard'] = tone_heard_sel

                align_trial_selections[task][subj_id][sess_id][region]['hit'] = hit
                align_trial_selections[task][subj_id][sess_id][region]['viol'] = viol
                align_trial_selections[task][subj_id][sess_id][region]['miss'] = miss
                align_trial_selections[task][subj_id][sess_id][region]['premature'] = premature
                align_trial_selections[task][subj_id][sess_id][region]['wrong_port'] = wrong_port
                align_trial_selections[task][subj_id][sess_id][region]['rewarded'] = rewarded
                align_trial_selections[task][subj_id][sess_id][region]['unrewarded'] = unrewarded

                # response side and lit port side relative to the implant
                region_side = implant_info[subj_id][region]['side']
                rel_resp_side = resp_side.apply(
                    lambda x: fpah.get_implant_rel_side(x, region_side) if not pd.isna(x) else None).to_numpy()
                rel_cue_side = trial_data['response_port'].where(trial_data['response_cue_start_time'].notna()).apply(
                    lambda x: fpah.get_implant_rel_side(x, region_side) if not pd.isna(x) else None).to_numpy()

                for side in ['contra', 'ipsi']:
                    align_trial_selections[task][subj_id][sess_id][region][side] = rel_resp_side == side
                    align_trial_selections[task][subj_id][sess_id][region]['cue_'+side] = rel_cue_side == side

                align_trial_selections[task][subj_id][sess_id][region]['into_reward'] = into_reward
                align_trial_selections[task][subj_id][sess_id][region]['out_of_reward'] = out_of_reward

                for name, sel in tone_sels.items():
                    align_trial_selections[task][subj_id][sess_id][region][name] = sel

                align_trial_selections[task][subj_id][sess_id][region]['same_side'] = same_side
                align_trial_selections[task][subj_id][sess_id][region]['diff_side'] = diff_side

                align_trial_selections[task][subj_id][sess_id][region]['prev_rewarded'] = prev_rewarded
                align_trial_selections[task][subj_id][sess_id][region]['prev_unrewarded'] = prev_unrewarded

                align_trial_selections[task][subj_id][sess_id][region]['prev_tone_same'] = prev_tone_same
                align_trial_selections[task][subj_id][sess_id][region]['prev_tone_diff'] = prev_tone_diff

                # get alignment specific selection vectors
                for align in alignments:
                    match align:
                        case Align.context_cue:
                            align_trial_selections[task][subj_id][sess_id][region][align] = context_cue_sel

                        case Align.tone:
                            align_trial_selections[task][subj_id][sess_id][region][align] = tone_heard_sel

                        case Align.tone_end:
                            align_trial_selections[task][subj_id][sess_id][region][align] = tone_end_sel

                        case Align.cue:
                            align_trial_selections[task][subj_id][sess_id][region][align] = cue_sel

                        case Align.resp:
                            align_trial_selections[task][subj_id][sess_id][region][align] = response

                        case Align.reward:
                            align_trial_selections[task][subj_id][sess_id][region][align] = reward_sel

                        case Align.cue_reward:
                            align_trial_selections[task][subj_id][sess_id][region][align] = norm_cue_reward_sel



# %% Set up average plot options

# modify these options to change what will be used in the average signal plots
plot_signals = ['z_dff_iso_baseline_fband'] # 'z_dff_iso',
plot_tasks = tasks.copy()
plot_ind_subj = True
plot_meta_subj = True
plot_per_subject = True # whether to have a plot per subject (True) or a plot per region (False)

use_se = True
ph = 3.5
pw = 5

gen_xlims = {'DMS': [-1,1.5], 'DLS': [-1,1.5], 'TS': [-1,1.5], 'NAc': [-1.5,2], 'PL': [-3,3]}
rew_xlims = {'DMS': [-1,2], 'DLS': [-1,2], 'TS': [-1,2], 'NAc': [-2,4], 'PL': [-3,15]}
ctx_xlims = {'DMS': [-1,8], 'DLS': [-1,8], 'TS': [-1,8], 'NAc': [-2,8], 'PL': [-3,10]}

all_xlims = {Align.context_cue: ctx_xlims, Align.tone: gen_xlims, Align.tone_end: gen_xlims, Align.cue: gen_xlims, Align.resp: gen_xlims, Align.reward: rew_xlims,
             Align.cue_reward: None}

# reward time is the outcome time on all trials
align_titles = {Align.reward: 'Outcome', Align.cue_reward: 'Normalized Tone End, Cue, Response & Outcome'}
align_xlabels = {Align.reward: 'Time from outcome (s)', Align.cue_reward: 'Normalized Time from Cue to Outcome'}

# event positions in the time normalized alignment
norm_keys = {Align.cue_reward: ['tone_end', 'cue', 'response', 'outcome']}
# stagger labels onto two rows since neighboring events are close together
norm_labels = {Align.cue_reward: ['Tone End', '\nCue', 'Resp', '\nOutcome']}
norm_dashlines = {task: {align: [aligned_time[task]['events'][align][a] for a in norm_keys[align]] for align in norm_keys.keys()} for task in plot_tasks}

tone_dashlines = [2]
# response cue comes 0.5 s after tone end
tone_end_dashlines = [0.5]
# context cue end
ctx_dashlines = [5]

save_plots = True
show_plots = True
keep_figs_open = True

# folder for the pooled subject alignment plots, kept apart from the behavior figures in 'all'
all_align_folder = path.join('all', 'alignment plots')

# check whether a subject's region is in the excluded (region, side) list
def region_excluded(subj_id, region, excl_regions):
    if excl_regions is None or not subj_id in excl_regions:
        return False

    gen_region = get_subj_region_mapping([region])[region]
    return (gen_region, implant_info[subj_id][region]['side']) in excl_regions[subj_id]

# declare method to stack data matrices for the given task, alignment, and selection grouping
def stack_mats(task, align, trial_groups, signal_types=plot_signals, sub_sess_ids=None, stack_meta_subj=plot_meta_subj, align_sel_keys=None,
               excl_regions=None):

    # selection to use in place of the default alignment selection
    align_sel_key = align if align_sel_keys is None else align_sel_keys.get(align, align)

    if not utils.is_list(signal_types):
        signal_types = [signal_types]

    stacked_mat_dict = {sig: {subj: {} for subj in subj_ids} for sig in signal_types}
    weights_mat_dict = {sig: {subj: {} for subj in subj_ids} for sig in signal_types}

    for signal_type in signal_types:
        for subj_id in subj_ids:
            subj_regions = get_subj_regions(subj_id)
            sess_ids = list(align_trial_selections[task][subj_id].keys())

            if not sub_sess_ids is None:
                sess_ids = [s for s in sess_ids if s in sub_sess_ids]

            for region in subj_regions:
                stacked_mat_dict[signal_type][subj_id][region] = {}
                weights_mat_dict[signal_type][subj_id][region] = {}

                for group in trial_groups:

                    stacked_mats = []

                    for sess_id in sess_ids:

                        signal_align = align

                        # some sessions have different regions
                        if not region in aligned_signals[task][subj_id][sess_id][signal_type][signal_align]:
                            continue

                        # get trial selections
                        trial_sel = align_trial_selections[task][subj_id][sess_id][region][align_sel_key]
                        if '&' in group:
                            group_list = [g.strip() for g in group.split('&')]
                            for g in group_list:
                                trial_sel = trial_sel & align_trial_selections[task][subj_id][sess_id][region][g]
                        else:
                            trial_sel = trial_sel & align_trial_selections[task][subj_id][sess_id][region][group]

                        # get aligned data matrix
                        aligned_mat = aligned_signals[task][subj_id][sess_id][signal_type][signal_align][region]

                        stacked_mats.append(aligned_mat[trial_sel, :])

                    if len(stacked_mats) > 0:
                        stacked_mat_dict[signal_type][subj_id][region][group] = np.vstack(stacked_mats)
                    else:
                        stacked_mat_dict[signal_type][subj_id][region][group] = np.full_like(aligned_time[task]['t'][align][region][None,:], np.nan)

                    weights_mat_dict[signal_type][subj_id][region][group] = np.ones_like(stacked_mat_dict[signal_type][subj_id][region][group])

        if stack_meta_subj:
            # build region mapping since some animals have bilateral implants in the same region
            reg_mapping = {s: get_subj_region_mapping(implant_info[s].keys()) for s in subj_ids}

            stacked_mat_dict[signal_type]['all'] = {r: {g: np.full_like(aligned_time[task]['t'][align][r][None,:], np.nan) for g in trial_groups} for r in all_regions}
            weights_mat_dict[signal_type]['all'] = {r: {g: np.full_like(aligned_time[task]['t'][align][r][None,:], np.nan) for g in trial_groups} for r in all_regions}

            for s in subj_ids:
                subj_regions = get_subj_regions(s)

                for r in subj_regions:
                    if region_excluded(s, r, excl_regions):
                        continue

                    n_dups = sum([1 for r2, gr2 in reg_mapping[s].items() if gr2 == reg_mapping[s][r] and not region_excluded(s, r2, excl_regions)])

                    for group in trial_groups:
                        subj_group_mat = stacked_mat_dict[signal_type][s][r][group]
                        n_trials = np.sum(~np.all(np.isnan(subj_group_mat), axis=1))

                        if n_trials == 0:
                            continue

                        stacked_mat_dict[signal_type]['all'][reg_mapping[s][r]][group] = np.vstack([stacked_mat_dict[signal_type]['all'][reg_mapping[s][r]][group],
                                                                                                    subj_group_mat])

                        weights_mat_dict[signal_type]['all'][reg_mapping[s][r]][group] = np.vstack([weights_mat_dict[signal_type]['all'][reg_mapping[s][r]][group],
                                                                                                    np.full_like(subj_group_mat, 1/(n_dups*n_trials))])

    return stacked_mat_dict, weights_mat_dict

# declare method to save plots
def save_plot(fig, task, subjects, plot_name):
    if save_plots and not plot_name is None:
        if subjects == 'all':
            subjects = all_align_folder
        fpah.save_fig(fig, fpah.get_figure_save_path(beh_names[task], subjects, plot_name), bbox_inches='tight')

    if not show_plots:
        plt.close(fig)

# declare method to plot avg signals for the given plot_groups for one or more tasks, signal types, and alignments
def plot_avg_signals(plot_groups, group_labels, plot_group_titles, gen_title, aligns, subjects=subj_ids, sub_sess_ids=None, tasks=plot_tasks, signal_types=plot_signals,
                     xlims_dict=None, dashlines=None, legend_params=None, group_colors=None, gen_plot_name=None):

    if not utils.is_list(aligns):
        aligns = [aligns]

    if not utils.is_list(tasks):
        tasks = [tasks]

    if not utils.is_list(signal_types):
        signal_types = [signal_types]

    if xlims_dict is None:
        xlims_dict = all_xlims

    plot_subjects = []

    if plot_ind_subj:
        plot_subjects.extend(subjects)

    if plot_meta_subj:
        plot_subjects.append('all')

    all_groups = np.unique(utils.flatten(plot_groups))

    for task in tasks:
        for align in aligns:

            align_title = align_titles.get(align, fpah.get_align_title(align))
            x_label = align_xlabels.get(align, fpah.get_align_xlabel(align))

            align_xlims = xlims_dict[align]

            t = aligned_time[task]['t'][align]

            stacked_signals, weights = stack_mats(task, align, all_groups, signal_types=signal_types, sub_sess_ids=sub_sess_ids)

            x_ticks = None
            plot_x0 = True
            dashlines = None

            if align == Align.tone:
                dashlines = tone_dashlines
            elif align == Align.tone_end:
                dashlines = tone_end_dashlines
            elif align == Align.context_cue:
                dashlines = ctx_dashlines
            elif align in norm_keys:
                plot_x0 = False
                dashlines = norm_dashlines[task][align]
                x_ticks = {'ticks': dashlines, 'labels': norm_labels[align]}

            for signal_type in signal_types:
                _, y_label = fpah.get_signal_type_labels(signal_type)

                if plot_per_subject:
                    for subj in plot_subjects:

                        plot_stacked_signals = stacked_signals[signal_type][subj]
                        plot_weights = weights[signal_type][subj]

                        # preserves ordering of regions
                        plot_regions = sort_subj_regions(plot_stacked_signals.keys())

                        if subj == 'all':
                            plot_region_labels = plot_regions
                        else:
                            plot_region_labels = ['{} ({})'.format(r, implant_info[subj][r]['side']) for r in plot_regions]

                        # handle bilateral regions
                        reg_mapping = get_subj_region_mapping(plot_regions)
                        plot_t = {r: t[reg_mapping[r]] for r in plot_regions}
                        plot_xlims = None if align_xlims is None else {r: align_xlims[reg_mapping[r]] for r in plot_regions}

                        title = '{} Aligned to {} - Subj {}, {}'.format(gen_title, align_title, subj, beh_names[task])

                        fig, plotted = fpah.plot_avg_signals(plot_stacked_signals, plot_regions, plot_region_labels, plot_groups, plot_group_titles, group_labels,
                                                             plot_t, title, x_label, y_label, parents_on_rows=True, xlims=plot_xlims, dashlines=dashlines,
                                                             x_ticks=x_ticks, plot_x0=plot_x0, legend_params=legend_params, use_se=use_se,
                                                             group_colors=group_colors, ph=ph, pw=pw, weights_dict=plot_weights)

                        if plotted and not gen_plot_name is None:
                            save_plot(fig, task, subj, '{}_{}_{}'.format(align, gen_plot_name, signal_type))
                else:
                    for region in all_regions:

                        plot_stacked_signals = {}
                        plot_weights = {}
                        reg_subjects = []
                        plot_subject_labels = []

                        for subj in plot_subjects:
                            # handle subjects with bilateral regions
                            for subj_reg in stacked_signals[signal_type][subj].keys():
                                if region in subj_reg:
                                    if subj == 'all':
                                        subj_label = subj
                                    else:
                                        subj_label = '{} ({})'.format(subj, implant_info[subj][subj_reg]['side'])

                                    plot_stacked_signals[subj_label] = stacked_signals[signal_type][subj][subj_reg]
                                    plot_weights[subj_label] = weights[signal_type][subj][subj_reg]
                                    reg_subjects.append(subj_label)
                                    plot_subject_labels.append(subj_label)

                        plot_xlims = None if align_xlims is None else align_xlims[region]

                        title = '{} Aligned to {} - Region {}, {}'.format(gen_title, align_title, region, beh_names[task])

                        fig, plotted = fpah.plot_avg_signals(plot_stacked_signals, reg_subjects, plot_subject_labels, plot_groups, plot_group_titles, group_labels,
                                                             t[region], title, x_label, y_label, parents_on_rows=False, xlims=plot_xlims, dashlines=dashlines,
                                                             x_ticks=x_ticks, plot_x0=plot_x0, legend_params=legend_params, use_se=use_se,
                                                             group_colors=group_colors, ph=ph, pw=pw, weights_dict=plot_weights)


                        if plotted and not gen_plot_name is None:
                            save_plot(fig, task, region, '{}_{}_{}'.format(align, gen_plot_name, signal_type))

                if not plotted:
                    plt.close(fig)
                else:
                    plt.show()
                    if not keep_figs_open:
                        plt.close(fig)


def plot_avg_signals_multi_align(plot_groups, group_labels, plot_group_titles, gen_title, plot_aligns, subjects=subj_ids, sub_sess_ids=None, tasks=plot_tasks, signal_types=plot_signals,
                                 xlims_dict=None, dashlines=None, legend_params=None, group_colors=None, gen_plot_name=None, per_subject=None,
                                 align_sel_keys=None, excl_regions=None, plot_x0s=None, ax_xlims=None,
                                 y_label_override=None, x_label_overrides=None, ax_titles=True):

    if per_subject is None:
        per_subject = plot_per_subject

    if not utils.is_list(plot_aligns):
        plot_aligns = [plot_aligns]

    unique_aligns = np.unique(plot_aligns)

    if not utils.is_list(tasks):
        tasks = [tasks]

    if not utils.is_list(signal_types):
        signal_types = [signal_types]

    if xlims_dict is None:
        xlims_dict = all_xlims.copy()
    else:
        xlims_dict = xlims_dict.copy()

    plot_subjects = []
    if plot_ind_subj:
        plot_subjects.extend(subjects)

    if plot_meta_subj:
        plot_subjects.append('all')

    all_groups = np.unique(utils.flatten(plot_groups))

    for task in tasks:

        # first build all plotting informaton dictionaries by align
        t = {}
        dash_dict = {}
        ticks_dict = {}
        plot_x0 = {}
        x_labels = {}
        stacked_mats_all = {}
        weights_all = {}

        for align in unique_aligns:

            x_labels[align] = align_xlabels.get(align, fpah.get_align_xlabel(align))
            if not x_label_overrides is None and align in x_label_overrides:
                x_labels[align] = x_label_overrides[align]

            t_align = aligned_time[task]['t'][align]

            # multi align plots need limits for every alignment, show all of the time normalized signal
            if xlims_dict[align] is None:
                xlims_dict[align] = {r: [-1, len(t_align[r])] for r in t_align.keys()}

            align_stacked_mats, align_weights = stack_mats(task, align, all_groups, signal_types=signal_types, sub_sess_ids=sub_sess_ids,
                                                           align_sel_keys=align_sel_keys, excl_regions=excl_regions)

            t[align] = t_align
            stacked_mats_all[align] = align_stacked_mats
            weights_all[align] = align_weights

            dashes = None
            ticks = None
            px0 = True

            if align == Align.tone:
                dashes = tone_dashlines
            elif align == Align.tone_end:
                dashes = tone_end_dashlines
            elif align == Align.context_cue:
                dashes = ctx_dashlines
            elif align in norm_keys:
                px0 = False
                dashes = norm_dashlines[task][align]
                ticks = {'ticks': dashes, 'labels': norm_labels[align]}

            # dashlines passed in replace the defaults for their alignments
            if not dashlines is None and align in dashlines:
                dashes = dashlines[align]

            if not plot_x0s is None and align in plot_x0s:
                px0 = plot_x0s[align]

            dash_dict[align] = dashes
            ticks_dict[align] = ticks
            plot_x0[align] = px0

        # perform plotting
        for signal_type in signal_types:

            _, y_label = fpah.get_signal_type_labels(signal_type)
            if not y_label_override is None:
                y_label = y_label_override

            if per_subject:
                for subj in plot_subjects:
                    plot_stacked_signals = {}
                    plot_weights = {}
                    plot_t = {}
                    plot_xlims = {}

                    if subj == 'all':
                        plot_regions = sort_subj_regions(all_regions)
                        plot_region_labels = plot_regions
                    else:
                        plot_regions = [r for r in get_subj_regions(subj) if not region_excluded(subj, r, excl_regions)]
                        plot_region_labels = ['{} ({})'.format(r, implant_info[subj][r]['side']) for r in plot_regions]

                    # handle bilateral regions
                    reg_mapping = get_subj_region_mapping(plot_regions)

                    for align in unique_aligns:

                        plot_stacked_signals[align] = stacked_mats_all[align][signal_type][subj]
                        plot_weights[align] = weights_all[align][signal_type][subj]

                        plot_t[align] = {r: t[align][reg_mapping[r]] for r in plot_regions}
                        plot_xlims[align] = None if xlims_dict[align] is None else {r: xlims_dict[align][reg_mapping[r]] for r in plot_regions}

                    title = '{} - Subj {}, {}'.format(gen_title, subj, beh_names[task])

                    fig, plotted = fpah.plot_avg_signals_multi_align(plot_stacked_signals, plot_aligns, plot_regions, plot_region_labels, plot_groups,
                                                                     plot_group_titles, group_labels, plot_t, title, x_labels, y_label, parents_on_rows=True,
                                                                     weights_dict=plot_weights, xlims=plot_xlims, dashlines=dash_dict, x_ticks=ticks_dict,
                                                                     plot_x0=plot_x0, legend_params=legend_params, use_se=use_se, group_colors=group_colors, ph=ph, pw=pw)

                    # set x axis limits and titles after plotting
                    for i, r in enumerate(plot_regions):
                        for j, align in enumerate(plot_aligns):
                            ax = fig.axes[i*len(plot_aligns)+j]
                            if not ax_xlims is None and align in ax_xlims:
                                ax.set_xlim(ax_xlims[align][reg_mapping[r]])
                            if not ax_titles:
                                ax.set_title('')

                    if plotted and not gen_plot_name is None:
                        save_plot(fig, task, subj, '{}_{}_{}'.format('_'.join(unique_aligns), gen_plot_name, signal_type))

            else:
                for region in all_regions:
                    # skip regions no subject has
                    if not any(region in r for s in subjects for r in get_subj_regions(s)):
                        continue

                    plot_stacked_signals = {a: {} for a in unique_aligns}
                    plot_weights = {a: {} for a in unique_aligns}
                    plot_t = {a: {} for a in unique_aligns}
                    plot_xlims = {a: {} for a in unique_aligns}
                    reg_subjects = []

                    for align in unique_aligns:
                        for subj in plot_subjects:
                            # handle subjects with bilateral regions
                            for subj_reg in stacked_mats_all[align][signal_type][subj].keys():
                                if region in subj_reg and not (subj != 'all' and region_excluded(subj, subj_reg, excl_regions)):
                                    if subj == 'all':
                                        subj_label = subj
                                    else:
                                        subj_label = '{} ({})'.format(subj, implant_info[subj][subj_reg]['side'])

                                    plot_stacked_signals[align][subj_label] = stacked_mats_all[align][signal_type][subj][subj_reg]
                                    plot_weights[align][subj_label] = weights_all[align][signal_type][subj][subj_reg]
                                    plot_t[align][subj_label] = t[align][region]
                                    plot_xlims[align][subj_label] = xlims_dict[align][region]

                                    if not subj_label in reg_subjects:
                                        reg_subjects.append(subj_label)

                    plot_subject_labels = reg_subjects

                    title = '{} - Region {}, {}'.format(gen_title, region, beh_names[task])

                    fig, plotted = fpah.plot_avg_signals_multi_align(plot_stacked_signals, plot_aligns, reg_subjects, plot_subject_labels, plot_groups,
                                                                     plot_group_titles, group_labels, plot_t, title, x_labels, y_label, parents_on_rows=True,
                                                                     weights_dict=plot_weights, xlims=plot_xlims, dashlines=dash_dict, x_ticks=ticks_dict,
                                                                     plot_x0=plot_x0, legend_params=legend_params, use_se=use_se, group_colors=group_colors, ph=ph, pw=pw)

                    if plotted and not gen_plot_name is None:
                        save_plot(fig, task, region, '{}_{}_{}'.format('_'.join(unique_aligns), gen_plot_name, signal_type))

            if not plotted:
                plt.close(fig)
            else:
                plt.show()
                if not keep_figs_open:
                    plt.close(fig)

# %% Context cue into vs out of the reward context

plot_groups = [['into_reward', 'out_of_reward']]
group_labels = {'into_reward': 'Into Reward', 'out_of_reward': 'Out of Reward'}

plot_titles = ['Context Transition']
gen_title = 'Context Cue by Transition'
gen_plot_name = 'context_transition'

aligns = [Align.context_cue]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Tones

plot_groups = [['tone_2.0', 'tone_4.5', 'tone_9.5', 'tone_no_resp']]
group_labels = {'tone_2.0': '2.0 s', 'tone_4.5': '4.5 s', 'tone_9.5': '9.5 s', 'tone_no_resp': 'No Response'}

plot_titles = ['Tone']
gen_title = 'Tone'
gen_plot_name = 'tone_type'

aligns = [Align.tone, Align.tone_end]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Outcome

group_labels = {'hit': 'Hit', 'premature': 'Premature', 'wrong_port': 'Wrong Port', 'miss': 'Miss'}

# premature trials have no response cue, misses have no response
plot_groups = [['hit', 'premature', 'wrong_port', 'miss']]
plot_titles = ['Outcome']
gen_title = 'Outcome'
gen_plot_name = 'outcome'

aligns = [Align.tone]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

plot_groups = [['hit', 'wrong_port', 'miss']]
aligns = [Align.cue]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

plot_groups = [['hit', 'premature', 'wrong_port']]
aligns = [Align.resp]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Tone by outcome

tones = ['2.0', '4.5', '9.5']
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s'}
outcome_labels = {'hit': 'Hit', 'premature': 'Premature', 'wrong_port': 'Wrong Port', 'miss': 'Miss'}

# outcomes to plot at each alignment, premature trials end before the tone and have no response cue
align_outcomes = {Align.tone: ['hit', 'premature', 'wrong_port', 'miss'],
                  Align.tone_end: ['hit', 'wrong_port', 'miss'],
                  Align.cue: ['hit', 'wrong_port', 'miss']}

for align, outcomes in align_outcomes.items():

    # one column per tone, outcomes within each column
    plot_groups = []
    group_labels = {}
    for tone in tones:
        tone_groups = []
        for outcome in outcomes:
            group = 'tone_{} & {}'.format(tone, outcome)
            tone_groups.append(group)
            group_labels[group] = outcome_labels[outcome]
        plot_groups.append(tone_groups)

    plot_titles = ['{} Tone'.format(tone_labels[t]) for t in tones]

    plot_avg_signals(plot_groups, group_labels, plot_titles, 'Outcome by Tone', align, gen_plot_name='outcome_by_tone')

    # one column per outcome, tones within each column
    plot_groups = []
    group_labels = {}
    for outcome in outcomes:
        outcome_groups = []
        for tone in tones:
            group = 'tone_{} & {}'.format(tone, outcome)
            outcome_groups.append(group)
            group_labels[group] = tone_labels[tone]
        plot_groups.append(outcome_groups)

    plot_titles = [outcome_labels[o] for o in outcomes]

    plot_avg_signals(plot_groups, group_labels, plot_titles, 'Tone by Outcome', align, gen_plot_name='tone_by_outcome')

# %% Tone start and end

tones = ['2.0', '4.5', '9.5']
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s'}
outcome_labels = {'hit': 'Hit', 'premature': 'Premature', 'wrong_port': 'Wrong Port', 'miss': 'Miss'}

# premature trials end before the tone does
start_outcomes = ['hit', 'premature', 'wrong_port', 'miss']
end_outcomes = ['hit', 'wrong_port', 'miss']

aligns = [Align.tone, Align.tone_end]
align_labels = ['Tone Start', 'Tone End']

# by tone
tone_groups = ['tone_2.0', 'tone_4.5', 'tone_9.5', 'tone_no_resp']
plot_groups = [tone_groups, tone_groups]
group_labels = {'tone_2.0': '2.0 s', 'tone_4.5': '4.5 s', 'tone_9.5': '9.5 s', 'tone_no_resp': 'No Response'}

plot_avg_signals_multi_align(plot_groups, group_labels, align_labels, 'Tone Start and End by Tone', aligns, gen_plot_name='tone_on_off_tone')

# presentation version, same window in every region, without 422 right DMS
pres_xlims = all_xlims.copy()
pres_xlims[Align.tone] = {r: [-2, lims[1]] for r, lims in gen_xlims.items()}
pres_xlims[Align.tone_end] = {r: [-1, 1.5] for r in gen_xlims.keys()}

# no tone end line at tone start
pres_dashlines = {Align.tone: None}
pres_excl_regions = {422: [('DMS', 'right')]}

plot_avg_signals_multi_align(plot_groups, group_labels, align_labels, 'Tone Start and End by Tone', aligns, xlims_dict=pres_xlims,
                             dashlines=pres_dashlines, excl_regions=pres_excl_regions, gen_plot_name='tone_on_off_tone_pres')

# by tone with premature trials, aligned to the scheduled tone end
plot_avg_signals_multi_align(plot_groups, group_labels, align_labels, 'Tone Start and End by Tone, Incl. Premature', aligns,
                             gen_plot_name='tone_on_off_tone_with_prem', align_sel_keys={Align.tone_end: 'tone_heard'})

# by outcome
plot_groups = [start_outcomes, end_outcomes]

plot_avg_signals_multi_align(plot_groups, outcome_labels, align_labels, 'Tone Start and End by Outcome', aligns, gen_plot_name='tone_on_off_outcome')

# hit vs miss
plot_groups = [['hit', 'miss'], ['hit', 'miss']]

plot_avg_signals_multi_align(plot_groups, outcome_labels, align_labels, 'Tone Start and End, Hit vs Miss', aligns, gen_plot_name='tone_on_off_hit_miss')

# outcome within each tone, start and end side by side
plot_groups = []
plot_aligns = []
plot_titles = []
group_labels = {}
for tone in tones:
    for align, align_label, outcomes in zip(aligns, align_labels, [start_outcomes, end_outcomes]):
        groups = ['tone_{} & {}'.format(tone, o) for o in outcomes]
        group_labels.update({g: outcome_labels[o] for g, o in zip(groups, outcomes)})
        plot_groups.append(groups)
        plot_aligns.append(align)
        plot_titles.append('{} Tone, {}'.format(tone_labels[tone], align_label))

plot_avg_signals_multi_align(plot_groups, group_labels, plot_titles, 'Tone Start and End, Outcome by Tone', plot_aligns, gen_plot_name='tone_on_off_outcome_by_tone')

# %% Tone start and end by region, one row per subject

aligns = [Align.tone, Align.tone_end]
align_labels = ['Tone Start', 'Tone End']

# by tone
tone_groups = ['tone_2.0', 'tone_4.5', 'tone_9.5', 'tone_no_resp']
plot_groups = [tone_groups, tone_groups]
group_labels = {'tone_2.0': '2.0 s', 'tone_4.5': '4.5 s', 'tone_9.5': '9.5 s', 'tone_no_resp': 'No Response'}

plot_avg_signals_multi_align(plot_groups, group_labels, align_labels, 'Tone Start and End by Tone', aligns, gen_plot_name='tone_on_off_tone', per_subject=False)

# by outcome, premature trials end before the tone does
outcome_labels = {'hit': 'Hit', 'premature': 'Premature', 'wrong_port': 'Wrong Port', 'miss': 'Miss'}
plot_groups = [['hit', 'premature', 'wrong_port', 'miss'], ['hit', 'wrong_port', 'miss']]

plot_avg_signals_multi_align(plot_groups, outcome_labels, align_labels, 'Tone Start and End by Outcome', aligns, gen_plot_name='tone_on_off_outcome', per_subject=False)

# %% Time normalized cue to outcome

# only trials with a response cue and a response, so hits and wrong port pokes
aligns = [Align.cue_reward]

# outcome and tone
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s'}
plot_groups = [['hit', 'wrong_port'],
               ['hit & tone_{}'.format(t) for t in tone_labels.keys()],
               ['wrong_port & tone_{}'.format(t) for t in tone_labels.keys()]]
group_labels = {'hit': 'Hit', 'wrong_port': 'Wrong Port'}
group_labels.update({'{} & tone_{}'.format(o, t): l for o in ['hit', 'wrong_port'] for t, l in tone_labels.items()})
plot_titles = ['Outcome', 'Hits by Tone', 'Wrong Port by Tone']

plot_avg_signals(plot_groups, group_labels, plot_titles, 'Outcome and Tone', aligns, gen_plot_name='outcome_tone')

# side relative to the implant, lit side and poked side only differ on wrong port trials
plot_groups = [['cue_contra', 'cue_ipsi'], ['contra', 'ipsi'],
               ['contra & rewarded', 'contra & unrewarded', 'ipsi & rewarded', 'ipsi & unrewarded']]
group_labels = {'cue_contra': 'Contra', 'cue_ipsi': 'Ipsi', 'contra': 'Contra', 'ipsi': 'Ipsi',
                'contra & rewarded': 'Contra Rewarded', 'contra & unrewarded': 'Contra Unrewarded',
                'ipsi & rewarded': 'Ipsi Rewarded', 'ipsi & unrewarded': 'Ipsi Unrewarded'}
plot_titles = ['Lit Port Side', 'Response Side', 'Response Side by Reward']

plot_avg_signals(plot_groups, group_labels, plot_titles, 'Side Relative to Implant', aligns, gen_plot_name='side')

# %% Pooled responses at tone start, tone end, response cue and outcome

# premature pokes end the tone early and have no response cue, so they are only in the tone start and outcome plots
group_labels = {'response': 'All Responses', 'rewarded': 'Rewarded', 'unrewarded': 'Unrewarded'}

aligns = [Align.tone, Align.cue_reward, Align.reward]
plot_titles = ['Tone Start', 'Tone End to Outcome', 'Outcome']

# pooled at tone start and in the time normalized tone end to outcome, split by reward at the outcome
plot_groups = [['response'], ['response'], ['rewarded', 'unrewarded']]
group_colors = [['k'], ['k'], ['C0', 'C1']]

# time normalized signal from 0.5 s before tone end to the outcome
norm_outcome_bin = aligned_time[plot_tasks[0]]['events'][Align.cue_reward]['outcome']
pooled_xlims = all_xlims.copy()
pooled_xlims[Align.cue_reward] = {r: [-0.5, norm_outcome_bin+0.5] for r in gen_xlims.keys()}
# outcome from 0 s onward, without the line at 0
pooled_xlims[Align.reward] = {r: [-dt/2, lims[1]] for r, lims in rew_xlims.items()}
pooled_ax_xlims = {Align.reward: {r: [0, lims[1]] for r, lims in rew_xlims.items()}}

# tone start from -1 to 2 s in every region
pooled_xlims[Align.tone] = {r: [-1-dt/2, 2+dt/2] for r in gen_xlims.keys()}
pooled_ax_xlims[Align.tone] = {r: [-1, 2] for r in gen_xlims.keys()}
pooled_plot_x0s = {Align.reward: False}

pooled_excl_regions = {422: [('DMS', 'right')]}
pooled_font_size = 20
pooled_font_rc = {k: pooled_font_size for k in ['font.size', 'axes.labelsize', 'axes.titlesize', 'xtick.labelsize',
                                                'ytick.labelsize', 'legend.fontsize', 'figure.titlesize']}

# short y label so it fits at the larger font, no x label under the event labels
pooled_y_label = 'Z-dF/F'
pooled_x_labels = {Align.cue_reward: ''}

# all subjects only
with plt.rc_context(pooled_font_rc):
    plot_avg_signals_multi_align(plot_groups, group_labels, plot_titles, 'Pooled Responses', aligns, subjects=[], xlims_dict=pooled_xlims,
                                 group_colors=group_colors, legend_params=False, ax_titles=False, excl_regions=pooled_excl_regions,
                                 plot_x0s=pooled_plot_x0s, ax_xlims=pooled_ax_xlims, dashlines={Align.tone: None},
                                 y_label_override=pooled_y_label, x_label_overrides=pooled_x_labels, gen_plot_name='pooled_resp')

# %% Rewarded vs unrewarded

# premature trials have no response cue, so these are aligned to the response poke and the outcome
plot_groups = [['rewarded', 'unrewarded'], ['rewarded', 'premature', 'wrong_port']]
group_labels = {'rewarded': 'Rewarded', 'unrewarded': 'Unrewarded', 'premature': 'Premature', 'wrong_port': 'Wrong Port'}

plot_titles = ['Rewarded vs Unrewarded', 'Unrewarded Split']
gen_title = 'Rewarded vs Unrewarded'
gen_plot_name = 'rew_unrew'

aligns = [Align.resp, Align.reward]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# rewarded vs unrewarded at the outcome only
plot_groups = [['rewarded', 'unrewarded']]
group_labels = {'rewarded': 'Rewarded', 'unrewarded': 'Unrewarded'}

plot_titles = ['Rewarded vs Unrewarded']
gen_title = 'Rewarded vs Unrewarded'
gen_plot_name = 'rew_unrew_outcome'

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, [Align.reward], gen_plot_name=gen_plot_name)

# rewarded and unrewarded in separate columns at the outcome
plot_groups = [['rewarded'], ['unrewarded']]
plot_titles = ['Rewarded', 'Unrewarded']
gen_plot_name = 'rew_unrew_outcome_cols'

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, [Align.reward], gen_plot_name=gen_plot_name)

# unrewarded trials by tone
tones = ['2.0', '4.5', '9.5']
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s'}
outcomes = ['unrewarded', 'premature', 'wrong_port']
plot_groups = []
group_labels = {}
for outcome in outcomes:
    outcome_groups = []
    for tone in tones:
        group = 'tone_{} & {}'.format(tone, outcome)
        outcome_groups.append(group)
        group_labels[group] = tone_labels[tone]
    plot_groups.append(outcome_groups)

plot_titles = ['Unrewarded', 'Premature', 'Wrong Port']
gen_title = 'Unrewarded by Tone'
gen_plot_name = 'unrew_tone'

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# rewarded vs wrong port, time normalized up to the outcome next to the outcome alignment
# premature trials have no response cue, so wrong port pokes are the only unrewarded trials in the normalized alignment
outcome_bin = aligned_time[plot_tasks[0]]['events'][Align.cue_reward]['outcome']
warp_xlims = all_xlims.copy()
warp_xlims[Align.cue_reward] = {r: [-1, outcome_bin] for r in aligned_time[plot_tasks[0]]['t'][Align.cue_reward].keys()}

plot_groups = [['rewarded', 'wrong_port'], ['rewarded', 'wrong_port']]
group_labels = {'rewarded': 'Rewarded', 'wrong_port': 'Wrong Port'}
plot_titles = ['Cue to Outcome', 'Outcome']
aligns = [Align.cue_reward, Align.reward]

plot_avg_signals_multi_align(plot_groups, group_labels, plot_titles, 'Rewarded vs Wrong Port', aligns, xlims_dict=warp_xlims, gen_plot_name='rew_wrong_port')

# %% Side relative to the implant

gen_title = 'Side Relative to Implant'
gen_plot_name = 'side'

# lit side (cue_) and poked side, each also split by reward, lit and poked side only differ on wrong port trials
group_labels = {}
for prefix in ['cue_', '']:
    for side in ['contra', 'ipsi']:
        group_labels[prefix+side] = side.capitalize()
        for rew in ['rewarded', 'unrewarded']:
            group_labels['{}{} & {}'.format(prefix, side, rew)] = '{} {}'.format(side.capitalize(), rew.capitalize())

def get_side_groups(prefix):
    return [[prefix+'contra', prefix+'ipsi'],
            ['{}{} & {}'.format(prefix, s, r) for s in ['contra', 'ipsi'] for r in ['rewarded', 'unrewarded']]]

# premature trials have no response cue or lit port, so unrewarded trials at the response cue are wrong port pokes
plot_groups = get_side_groups('cue_') + get_side_groups('')
plot_titles = ['Lit Port Side', 'Lit Port Side by Reward', 'Response Side', 'Response Side by Reward']
aligns = [Align.cue, Align.reward]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# poked side at the response, also split by reward
plot_groups = get_side_groups('')
plot_titles = ['Response Side', 'Response Side by Reward']
aligns = [Align.resp]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Reward by tone

plot_groups = [['tone_2.0 & rewarded', 'tone_4.5 & rewarded', 'tone_9.5 & rewarded']]
group_labels = {'tone_2.0 & rewarded': '2.0 s', 'tone_4.5 & rewarded': '4.5 s', 'tone_9.5 & rewarded': '9.5 s'}

plot_titles = ['Tone']
gen_title = 'Reward by Tone'
gen_plot_name = 'reward_tone'

aligns = [Align.reward]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Response cue by tone, hits only

plot_groups = [['hit & tone_2.0', 'hit & tone_4.5', 'hit & tone_9.5']]
group_labels = {'hit & tone_2.0': '2.0 s', 'hit & tone_4.5': '4.5 s', 'hit & tone_9.5': '9.5 s'}

plot_titles = ['Tone, Hits']
gen_title = 'Hits by Tone'
gen_plot_name = 'hit_tone'

aligns = [Align.cue, Align.resp]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Hits vs wrong port at the response cue and response

# hits vs wrong port without time normalization, all tones and by tone
outcomes = ['hit', 'wrong_port']
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s'}
group_labels = {'hit': 'Hit', 'wrong_port': 'Wrong Port'}

plot_groups = [outcomes]
for tone in tone_labels.keys():
    groups = ['tone_{} & {}'.format(tone, o) for o in outcomes]
    group_labels.update({g: group_labels[o] for g, o in zip(groups, outcomes)})
    plot_groups.append(groups)
plot_titles = ['All Tones'] + ['{} Tone'.format(l) for l in tone_labels.values()]

plot_avg_signals(plot_groups, group_labels, plot_titles, 'Hit vs Wrong Port', [Align.cue, Align.resp], gen_plot_name='hit_wrong_port')

# %% Response cue side relative to the previous trial

plot_groups = [['same_side', 'diff_side']]
group_labels = {'same_side': 'Same Side', 'diff_side': 'Different Side'}

plot_titles = ['Response Cue Side vs Previous Trial']
gen_title = 'Response Cue Side vs Previous Trial'
gen_plot_name = 'cue_side_prev'

aligns = [Align.cue, Align.resp]

plot_avg_signals(plot_groups, group_labels, plot_titles, gen_title, aligns, gen_plot_name=gen_plot_name)

# %% Previous outcome

# previous outcome is from the previous trial in the same epoch, misses and no response tones are unrewarded
prev_outcomes = ['prev_rewarded', 'prev_unrewarded']
prev_labels = {'prev_rewarded': 'Prev Rewarded', 'prev_unrewarded': 'Prev Unrewarded'}

# all trials
plot_groups = [prev_outcomes]
plot_titles = ['Previous Outcome']

plot_avg_signals(plot_groups, prev_labels, plot_titles, 'Previous Outcome', [Align.tone, Align.cue_reward], gen_plot_name='prev_outcome')

# by tone
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s', 'no_resp': 'No Response'}
plot_groups = []
group_labels = {}
for tone in tone_labels.keys():
    groups = ['tone_{} & {}'.format(tone, p) for p in prev_outcomes]
    group_labels.update({g: prev_labels[p] for g, p in zip(groups, prev_outcomes)})
    plot_groups.append(groups)
plot_titles = ['{} Tone'.format(l) for l in tone_labels.values()]

plot_avg_signals(plot_groups, group_labels, plot_titles, 'Previous Outcome by Tone', [Align.tone, Align.tone_end], gen_plot_name='prev_outcome_tone')

# by current outcome, unrewarded trials in the normalized alignment are only wrong port pokes
outcome_labels = {'rewarded': 'Rewarded', 'unrewarded': 'Unrewarded'}
plot_groups = []
group_labels = {}
for outcome in outcome_labels.keys():
    groups = ['{} & {}'.format(outcome, p) for p in prev_outcomes]
    group_labels.update({g: prev_labels[p] for g, p in zip(groups, prev_outcomes)})
    plot_groups.append(groups)
plot_titles = ['Current {}'.format(l) for l in outcome_labels.values()]

plot_avg_signals(plot_groups, group_labels, plot_titles, 'Previous Outcome by Current Outcome', [Align.reward, Align.cue_reward], gen_plot_name='prev_outcome_cur_outcome')

# %% Previous tone

# previous tone is from the previous trial in the same epoch, the no response tone counts as a tone
prev_tones = ['prev_tone_same', 'prev_tone_diff']
prev_labels = {'prev_tone_same': 'Same Tone', 'prev_tone_diff': 'Different Tone'}

# by current tone
tone_labels = {'2.0': '2.0 s', '4.5': '4.5 s', '9.5': '9.5 s', 'no_resp': 'No Response'}
plot_groups = []
group_labels = {}
for tone in tone_labels.keys():
    groups = ['tone_{} & {}'.format(tone, p) for p in prev_tones]
    group_labels.update({g: prev_labels[p] for g, p in zip(groups, prev_tones)})
    plot_groups.append(groups)
plot_titles = ['{} Tone'.format(l) for l in tone_labels.values()]

plot_avg_signals(plot_groups, group_labels, plot_titles, 'Previous Tone by Tone', [Align.tone, Align.tone_end], gen_plot_name='prev_tone_tone')

# %% Make a presentation of the alignment plots

ppt_path = path.join(fpah.get_base_figure_save_path(), '{} - alignment plots.pptx'.format(beh_name))
ppt_aligns = [Align.context_cue, Align.tone, Align.tone_end, Align.cue, Align.resp, Align.reward, Align.cue_reward]
ppt_subjects = [all_align_folder] + [str(s) for s in subj_ids]

# don't overwrite an existing presentation
if path.exists(ppt_path):
    print('{} already exists, rename or delete it to remake it'.format(ppt_path))
else:
    fpah.generate_figure_ppt(ppt_path, group_by=['alignment', 'filename', 'subject'], behaviors=beh_name,
                             subjects=ppt_subjects, alignments=ppt_aligns, signal_types=plot_signals,
                             image_title_groups=['subject'])

# %% Calculate task epoch labels

view_states = False
recalculate = False

def label_interval(start, end, label, sess_epoch_t_labels):
    if np.isnan(start) or np.isnan(end) or end <= start:
        return

    t_sel = (t >= start) & (t < end)
    sess_epoch_t_labels[t_sel] = label

# time cutoff between center port on or last lick, whichever is later, and next poke in to determine disengaged states
engage_iti_thresh = 15
cpoke_thresh = 0.5
sess_end_max = 60 # maximum time to label the session end
epochs = ['Engaged ITI', 'Disengaged ITI', 'Cpoke to Response', 'Reward Response to Lick End',
          'Unreward Response to Lick End', 'Session End', 'All']

filename = 'context_opcond_task_epoch_data'
save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        epoch_t_labels = saved_data['epoch_t_labels']
        engage_metadata = saved_data['metadata']

        recalculate = engage_metadata['engage_iti_thresh'] != engage_iti_thresh

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    epoch_t_labels = {subjid: {task: {} for task in tasks} for subjid in subj_ids}

for subj_id in subj_ids:

    if not subj_id in epoch_t_labels:
        epoch_t_labels[subj_id] = {task: {} for task in tasks}

    for task in tasks:

        if not subj_id in sess_ids:
            continue

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        for sess_id in subj_sess_ids:

            if sess_id in epoch_t_labels[subj_id][task]:
                continue

            fp_data = loc_db.get_sess_fp_data(sess_id)['fp_data'][subj_id][sess_id]
            t = fp_data['time']

            # find engaged and disengaged states
            trial_data = sess_data[sess_data['sessid'] == sess_id]

            trial_start_ts = fp_data['trial_start_ts']

            cport_on_ts = trial_start_ts[:-1] + trial_data['cport_on_time'].to_numpy()
            cpoke_in_ts = trial_start_ts[:-1] + trial_data['cpoke_in_time'].to_numpy()
            cpoke_out_ts = trial_start_ts[:-1] + trial_data['cpoke_out_time'].to_numpy()
            response_ts = trial_start_ts[:-1] + trial_data['response_time'].to_numpy()
            outcome_ts = trial_start_ts[:-1] + trial_data['reward_time'].to_numpy()
            lick_end_ts = trial_start_ts[:-1] + trial_data['lick_stop_time'].to_numpy()

            rewarded = trial_data['rewarded'].to_numpy()

            sess_epoch_t_labels = np.full(t.shape, 'Disengaged ITI', dtype=object)

            for i in range(len(trial_data)):

                # determine ITI start from previous trial
                if i == 0:
                    iti_start = t[0]
                elif not np.isnan(lick_end_ts[i-1]):
                    iti_start = lick_end_ts[i-1]
                elif not np.isnan(outcome_ts[i-1]):
                    iti_start = outcome_ts[i-1]
                elif not np.isnan(response_ts[i-1]):
                    iti_start = response_ts[i-1]
                elif not np.isnan(cpoke_out_ts[i-1]):
                    iti_start = cpoke_out_ts[i-1]
                else:
                    iti_start = trial_start_ts[i]

                # some trials the animal poked in while the next trial was being created
                # without having the pose tracking, just start the cpoke in from the start of the trial
                if np.isnan(cpoke_in_ts[i]) and not np.isnan(cpoke_out_ts[i]):
                    cpoke_in = trial_start_ts[i]
                else:
                    cpoke_in = cpoke_in_ts[i]

                if (cpoke_in - iti_start) < engage_iti_thresh:
                    label_interval(iti_start, cpoke_in, 'Engaged ITI', sess_epoch_t_labels)

                # determine response time
                if not np.isnan(response_ts[i]):
                    resp_time = response_ts[i]
                else:
                    resp_time = cpoke_out_ts[i]

                if (resp_time - cpoke_in) > cpoke_thresh:
                    label_interval(cpoke_in, resp_time, 'Cpoke to Response', sess_epoch_t_labels)

                if rewarded[i]:
                    label_interval(resp_time, lick_end_ts[i], 'Reward Response to Lick End', sess_epoch_t_labels)
                else:
                    label_interval(resp_time, lick_end_ts[i], 'Unreward Response to Lick End', sess_epoch_t_labels)

            # label session end
            sess_end_start = max(t[-1]-sess_end_max, trial_start_ts[-1])
            label_interval(sess_end_start, t[-1], 'Session End', sess_epoch_t_labels)

            epoch_t_labels[subj_id][task][sess_id] = sess_epoch_t_labels

            if view_states:

                lines_dict = {'Cport On': cport_on_ts, 'Cpoke In': cpoke_in_ts, 'Cpoke Out': cpoke_out_ts, 'Response': response_ts, 'Lick End': lick_end_ts}

                fig, ax = plt.subplots(1, 1, sharex=True, layout='constrained', figsize=(12,4))

                fig.suptitle('Subject {}, Session {}'.format(subj_id, sess_id))

                for j, e in enumerate(epochs):
                    if e == 'All':
                        continue
                    ax.fill_between(t, 0, 1, where=(sess_epoch_t_labels == e), label=e,
                                    color='C{}'.format(j), alpha=0.4, transform=ax.get_xaxis_transform())

                for j, (name, lines) in enumerate(lines_dict.items()):
                    ax.vlines(lines, 0, 1, label=name, color='C{}'.format(j), linestyles='dashed',
                              transform=ax.get_xaxis_transform())

                ax.set_xlabel('Time (s)')
                ax.legend()
                plt.show()

with open(save_path, 'wb') as f:
    pickle.dump({'epoch_t_labels': epoch_t_labels,
                 'metadata': {'engage_iti_thresh': engage_iti_thresh}},
                f)


# define method to decimate epoch labels
def decimate_epoch_labels(labels, dec):
    if dec == 1:
        return labels

    pad_len = (-len(labels)) % dec

    if pad_len > 0:
        reshape_labels = np.concatenate([labels, np.full(pad_len, labels[-1])])
    else:
        reshape_labels = labels

    reshape_labels = np.reshape(reshape_labels, (-1, dec))

    dec_labels = np.array([Counter(row).most_common(1)[0][0] for row in reshape_labels])

    return dec_labels

# %% Calculate variance ratios of signals in each epoch

recalculate = False

signal_type = 'z_dff_iso_baseline_fband'

filename = 'context_opcond_epoch_var_ratios'
save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        epoch_var_ratios = saved_data['epoch_var_ratios']

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    epoch_var_ratios = {s: {t: {} for t in tasks} for s in subj_ids}

for subj_id in subj_ids:

    if not subj_id in epoch_var_ratios:
        epoch_var_ratios[subj_id] = {task: {} for task in tasks}

    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)

    n_regions = len(subj_regions)

    for task in tasks:

        if not subj_id in sess_ids or len(epoch_var_ratios[subj_id][task].keys()) == n_regions:
            continue

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        # aggregate signals by region and epoch labels
        stacked_signals = {r: [] for r in subj_regions}
        stacked_epoch_labels = []

        for sess_id in subj_sess_ids:

            fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                           baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t)
            fp_data = fp_data[subj_id][sess_id]

            stacked_epoch_labels.append(epoch_t_labels[subj_id][task][sess_id])

            for r in subj_regions:
                if r in fp_data['processed_signals']:
                    stacked_signals[r].append(fp_data['processed_signals'][r][signal_type])
                else:
                    stacked_signals[r].append(np.full(epoch_t_labels[subj_id][task][sess_id].shape, np.nan))

        stacked_epoch_labels = np.concatenate(stacked_epoch_labels)

        for r in subj_regions:
            stacked_signals[r] = np.concatenate(stacked_signals[r])
            epoch_var_ratios[subj_id][task][r] = {}

            # first calculate variance for each epoch in order to calculate pooled, within-epoch variance
            epoch_vars = {}

            for e in epochs:
                if e == 'All':
                    continue

                t_sel = stacked_epoch_labels == e
                epoch_signal = stacked_signals[r][t_sel]
                valid = ~np.isnan(epoch_signal)
                valid_signal = epoch_signal[valid]
                e_n = sum(valid)
                e_mean = np.mean(valid_signal)
                e_var = np.sum((valid_signal - e_mean)**2)/e_n
                epoch_vars[e] = {'mean': e_mean, 'var': e_var, 'n': e_n}

            all_valid = ~np.isnan(stacked_signals[r])
            all_mean = np.mean(stacked_signals[r][all_valid])
            all_n = sum(all_valid)
            pooled_var = np.sum([epoch_vars[e]['var']*epoch_vars[e]['n'] for e in epochs if not e == 'All'])/all_n
            pooled_std = np.sqrt(pooled_var)

            for e in epochs:
                if e == 'All':
                    continue

                var_ratio = epoch_vars[e]['var']/pooled_var
                var_shift = (np.sqrt(epoch_vars[e]['var']) - pooled_std)/pooled_std
                mean_shift = (epoch_vars[e]['mean'] - all_mean)/pooled_std

                epoch_var_ratios[subj_id][task][r][e] = {
                    'var': epoch_vars[e]['var'],
                    'mean': epoch_vars[e]['mean'],
                    'var_ratio': var_ratio,
                    'var_shift': var_shift,
                    'mean_shift': mean_shift,
                    'second_moment': var_ratio + mean_shift**2,
                    'n': epoch_vars[e]['n'],
                    'pooled_var': pooled_var,
                    'all_mean': all_mean
                }

        with open(save_path, 'wb') as f:
            pickle.dump({'epoch_var_ratios': epoch_var_ratios}, f)

# %% Plot epoch variance ratios TODO: plot var shift and scale shift in a scatter plot

plot_ind_subj = False

# first build dataframe for ease of plotting
frac_var_df = []
for s in subj_ids:

    subj_regions = get_subj_regions(s)
    reg_mapping = get_subj_region_mapping(subj_regions)

    for t in tasks:
        for r in subj_regions:
            subj_results = epoch_var_ratios[s][t][r]
            s_side = '{} ({})'.format(s, implant_info[s][r]['side'])

            for e in epochs:
                if e == 'All':
                    continue

                frac_var_df.append({'Subject': s, 'Subject (side)': s_side, 'Task': t, 'Subject Region': r, 'Region': reg_mapping[r], 'Epoch': e,
                                    'Var Ratio': subj_results[e]['var_ratio'],
                                    'Second Moment': subj_results[e]['second_moment'],
                                    'Var Ratio, Log2(r)': np.log2(subj_results[e]['var_ratio']),
                                    'Mean Shift, d': subj_results[e]['mean_shift'],
                                    'Combined, Log2(r+d^2)': np.log2(subj_results[e]['second_moment'])})

all_mets = ['Var Ratio, Log2(r)', 'Mean Shift, d', 'Combined, Log2(r+d^2)']

frac_var_df = pd.DataFrame(frac_var_df)
melt_frac_var = pd.melt(frac_var_df,
                        id_vars=['Subject (side)', 'Region', 'Task', 'Epoch'],
                        value_vars=all_mets,
                        var_name='Metric', value_name='value')

# plot variance fraction across epochs by subject/region

if plot_ind_subj:
    for r in all_regions:
        g = sb.catplot(melt_frac_var[melt_frac_var['Region'] == r], y='Epoch', x='value', hue='Task',
                       col='Subject (side)', row='Metric', row_order=all_mets, kind='bar', sharex=True, errorbar=None)
        fig = g.figure
        fig.suptitle('Epoch Signal Differences for {} by Subject'.format(r))
        fig.subplots_adjust(top=0.9)


# separate tasks
g = sb.catplot(melt_frac_var, y='Epoch', x='value', hue='Task', col='Region', col_order=all_regions,
               row='Metric', row_order=all_mets, kind='bar', sharex=False, errorbar='se')

fig = g.figure
fig.suptitle('Epoch Signal Differences, Separate Tasks')
fig.subplots_adjust(top=0.9)

g = sb.catplot(melt_frac_var, y='Epoch', x='value', hue='Region', col='Task', hue_order=all_regions,
               row='Metric', row_order=all_mets, kind='bar', sharex='row', errorbar='se', palette=region_colors)
fig = g.figure
fig.suptitle('Epoch Signal Differences, Separate Tasks')
fig.subplots_adjust(top=0.9)
fig.set_layout_engine("constrained")

# all tasks
g = sb.catplot(melt_frac_var, y='Epoch', x='value', col='Region', col_order=all_regions,
               row='Metric', row_order=all_mets, kind='bar', sharex=False, errorbar='se')
fig = g.figure
fig.suptitle('Epoch Signal Differences, All Tasks')
fig.subplots_adjust(top=0.9)

g = sb.catplot(melt_frac_var, y='Epoch', x='value', hue='Region', hue_order=all_regions,
               row='Metric', row_order=all_mets, kind='bar', sharex=False, errorbar='se', palette=region_colors)
fig = g.figure
fig.suptitle('Epoch Signal Differences, All Tasks')
fig.subplots_adjust(top=0.9)


# %% Calculate power spectra

f_min = 0.005

recalculate = False
reprocess_sess_ids = []

signal_types = ['z_dff_iso_baseline_fband'] # 'z_dff_iso_baseline'

filename = 'context_opcond_spectral_data'
save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        ps_data = saved_data['ps_data']
        freqs = saved_data['freqs']

        if saved_data['f_min'] != f_min:
            recalculate = True

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    ps_data = {subjid: {task: {} for task in tasks} for subjid in subj_ids}

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)

    if not subj_id in ps_data:
        ps_data[subj_id] = {task: {} for task in tasks}

    for task in tasks:

        if not subj_id in sess_ids:
            continue

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        for sess_id in subj_sess_ids:

            if sess_id in ps_data[subj_id][task] and not sess_id in reprocess_sess_ids and all([t in list(ps_data[subj_id][task][sess_id].keys()) for t in signal_types]):
                continue

            if sess_id not in ps_data[subj_id][task]:
                ps_data[subj_id][task][sess_id] = {}

            fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                           baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t)
            fp_data = fp_data[subj_id][sess_id]
            t = fp_data['time']
            dt = fp_data['dec_info']['decimated_dt']

            for signal_type in signal_types:
                if signal_type in ps_data[subj_id][task][sess_id]:
                    continue
                else:
                    ps_data[subj_id][task][sess_id][signal_type] = {r: {e: [] for e in epochs} for r in subj_regions}

                for region in subj_regions:
                    if not region in fp_data['processed_signals']:
                        continue

                    signal = fp_data['processed_signals'][region][signal_type]

                    for e in epochs:
                        if e == 'All':
                            t_sel = np.full_like(t, True, dtype=bool)
                        else:
                            t_sel = epoch_t_labels[subj_id][task][sess_id] == e

                        try:
                            freqs, ps = fp_utils.calc_power_spectra(signal, dt, f_min=f_min, t_sel=t_sel)
                        except ValueError as err:
                            print('Could not calculate power spectrum for subject {}, session {}, task {}, region {}, signal {}, epoch {}: {}'.format(
                                subj_id, sess_id, task, region, signal_type, e, err))
                            continue

                        ps_data[subj_id][task][sess_id][signal_type][region][e] = ps

                with open(save_path, 'wb') as f:
                    pickle.dump({'ps_data': ps_data,
                                 'freqs': freqs,
                                 'f_min': f_min},
                                f)

# %% calculate frequency cutoff by percentage of total power per subject and region

freq_cutoffs = [0.95, 0.99, 0.999]
freq_range = [0, 10]
analyze_tasks = tasks + ['all']
freq_cutoff_df = []

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)

    for signal_type in signal_types:
            for region in subj_regions:
                for task in analyze_tasks:
                    if task == 'all':
                        reg_ps = np.vstack([np.stack([ps_data[subj_id][t][s][signal_type][region] for s in ps_data[subj_id][t].keys()
                                                      if len(ps_data[subj_id][t][s][signal_type][region])> 0], axis=0) for t in tasks if len(ps_data[subj_id][t]) > 0])
                    else:
                        reg_ps = np.stack([ps_data[subj_id][task][s][signal_type][region] for s in ps_data[subj_id][task].keys()
                                           if len(ps_data[subj_id][task][s][signal_type][region]) > 0], axis=0)

                    freq_sel = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
                    tot_power = trapezoid(reg_ps[:, freq_sel], freqs[freq_sel], axis=1)

                    cum_power = cumulative_trapezoid(reg_ps[:, freq_sel], freqs[freq_sel], initial=0)

                    cum_power_prop = cum_power / tot_power[:,None]

                    results = {'subj_id': subj_id, 'task': task, 'region': region, 'general_region': reg_mapping[region]}
                    for cutoff in freq_cutoffs:
                        max_f = 0
                        for i in range(cum_power_prop.shape[0]):
                            cutoff_f = np.interp(cutoff, cum_power_prop[i,:], freqs[freq_sel])
                            if cutoff_f > max_f:
                                max_f = cutoff_f
                        results[cutoff] = max_f

                    freq_cutoff_df.append(results)

freq_cutoff_df = pd.DataFrame(freq_cutoff_df)

# first average over subject regions
avg_region_cutoff = freq_cutoff_df.groupby(['subj_id', 'general_region', 'task'])[freq_cutoffs].agg('mean').reset_index()
avg_region_cutoff = avg_region_cutoff.groupby(['general_region', 'task'])[freq_cutoffs].agg('mean').reset_index()

# %% Plot spectra

save_plots = False
show_plots = True

plot_ind_subj = False
plot_raw_spectra = False
plot_integrated_spectra = True
plot_band_prop = True

plot_sep_tasks = True
plot_sep_epochs = True
plot_all_epoch = False

freq_range = [0, 10]
prop_f_edges = np.concat([np.array([freq_range[0]]), 10**np.linspace(np.log10(0.1), np.log10(freq_range[1]), 20)])
prop_bands = [[v1, v2] for v1, v2 in zip(prop_f_edges[:-1], prop_f_edges[1:])]

# prop_bands = [[0,0.02], [0.02,0.1], [0.1,0.3], [0.3,1], [1,1.8], [1.8,4], [4,10]]
# prop_bands = [[0,0.06], [0.06,0.2], [0.2,0.6], [0.6,1], [1,2], [2,6], [6,10]]

band_array = np.array(prop_bands)
band_centers = band_array[:,0] + np.diff(band_array, axis=1)[:,0]/2

plot_tasks = tasks.copy() if plot_sep_tasks else []
plot_tasks.append('all')

plot_epochs = epochs.copy() if plot_sep_epochs else ['All']
if not plot_all_epoch:
    plot_epochs.remove('All')

plot_subj = []
if plot_ind_subj:
    plot_subj.extend(subj_ids.copy())
plot_subj.append('all')

plot_signals = ['z_dff_iso_baseline_fband']

def get_task_spectra(stacked_spectra, signal_type, subj, task, epoch, region):
    if task == 'all':
        all_task_spectra = [np.stack(stacked_spectra[signal_type][subj][t][epoch][region], axis=0) for t in tasks
                            if len(stacked_spectra[signal_type][subj][t][epoch][region]) > 0]
        if len(all_task_spectra) == 0:
            return None
        return np.vstack(all_task_spectra)
    else:
        if len(stacked_spectra[signal_type][subj][task][epoch][region]) == 0:
            return None
        return np.stack(stacked_spectra[signal_type][subj][task][epoch][region], axis=0)

def prep_spectra_for_plot(stacked_ps, integrated=False, relative=False):
    if integrated:
        band_ps = []
        for band in prop_bands:
            freq_sel = (freqs >= band[0]) & (freqs <= band[1])
            band_ps.append(utils.nan_trapezoid(stacked_ps[:, freq_sel], freqs[freq_sel], axis=1))
        band_ps = np.stack(band_ps, axis=1)
        if relative:
            ps_tot = np.nansum(band_ps, axis=1, keepdims=True)
            band_ps = band_ps / ps_tot * 100
        return band_ps
    return stacked_ps

def plot_stacked_spectra(ax, stacked_ps, label, color=None, integrated=False, logy=True, relative=False):
    plot_ps = prep_spectra_for_plot(stacked_ps, integrated=integrated, relative=relative)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if integrated:
            plot_utils.plot_shaded_error(band_centers, np.nanmean(plot_ps, axis=0),
                                         y_err=utils.stderr(plot_ps, axis=0), ax=ax, label=label, color=color)
            ax.set_xlabel('Frequency Band Center (Hz)')
        else:
            freq_sel = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
            plot_utils.plot_shaded_error(freqs[freq_sel], np.nanmean(plot_ps, axis=0)[freq_sel],
                                         y_err=utils.stderr(plot_ps, axis=0)[freq_sel], ax=ax, label=label, color=color)
            ax.set_xlabel('Frequency (Hz)')

        ax.set_xscale('log')
        if logy:
            ax.set_yscale('log')

def save_spectra_plot(fig, subj, plot_name):
    if save_plots and not plot_name is None:
        fpah.save_fig(fig, fpah.get_figure_save_path('Power Spectra', subj, plot_name))

    if not show_plots:
        plt.close(fig)

# stack spectra by epoch and average bilateral regions within session for the meta-subject
stacked_spectra = {sig: {s: {t: {e: {r: [] for r in get_subj_regions(s)} for e in epochs} for t in tasks} for s in subj_ids} for sig in plot_signals}
for signal_type in plot_signals:
    stacked_spectra[signal_type]['all'] = {t: {e: {r: [] for r in all_regions} for e in epochs} for t in tasks}

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)
    subj_unique_regions = np.unique(list(reg_mapping.values()))

    for task in tasks:
        if not subj_id in ps_data or not task in ps_data[subj_id]:
            continue

        for sess_id in ps_data[subj_id][task].keys():
            for signal_type in plot_signals:
                if not signal_type in ps_data[subj_id][task][sess_id]:
                    continue

                for epoch in epochs:

                    all_region_spectra = {r: [] for r in subj_unique_regions}

                    for region in subj_regions:
                        if (not region in ps_data[subj_id][task][sess_id][signal_type]
                                or not epoch in ps_data[subj_id][task][sess_id][signal_type][region]):
                            continue

                        sess_reg_ps = ps_data[subj_id][task][sess_id][signal_type][region][epoch]
                        if len(sess_reg_ps) == 0:
                            continue

                        stacked_spectra[signal_type][subj_id][task][epoch][region].append(sess_reg_ps)
                        all_region_spectra[reg_mapping[region]].append(sess_reg_ps)

                    for region in subj_unique_regions:
                        if len(all_region_spectra[region]) > 0:
                            avg_ps = np.nanmean(np.stack(all_region_spectra[region], axis=0), axis=0)
                            stacked_spectra[signal_type]['all'][task][epoch][region].append(avg_ps)

spectra_plot_types = []
if plot_raw_spectra:
    spectra_plot_types.append(('raw', False, False, True, 'Power Spectral Density (V^2/Hz)', 'Power Spectra'))
if plot_integrated_spectra:
    spectra_plot_types.append(('integrated', True, False, True, 'Integrated Power (V^2)', 'Integrated Band Power'))
if plot_band_prop:
    spectra_plot_types.append(('band proportion', True, True, True, 'Relative Power (%)', 'Power Proportion'))

for signal_type in plot_signals:
    signal_label = fpah.get_signal_type_labels(signal_type)[0]

    for plot_type, integrated, relative, logy, y_label, plot_title in spectra_plot_types:

        # plot each epoch separately
        for subj in plot_subj:
            if subj == 'all':
                subj_regions = all_regions
            else:
                subj_regions = get_subj_regions(subj)

            fig, axs = plt.subplots(len(plot_tasks), len(plot_epochs), figsize=(4*len(plot_epochs), 4*len(plot_tasks)),
                                    layout='constrained', sharey=True)
            fig.suptitle('Regional {} for Subject {} by Epoch\n{}'.format(plot_title, subj, signal_label))

            axs = np.reshape(axs, (len(plot_tasks), len(plot_epochs)))
            handles = []
            labels = []

            for i, epoch in enumerate(plot_epochs):
                for j, task in enumerate(plot_tasks):
                    ax = axs[j,i]
                    ax.set_title('{}, {}'.format(plot_beh_names[task], epoch))

                    for k, region in enumerate(subj_regions):
                        stacked_ps = get_task_spectra(stacked_spectra, signal_type, subj, task, epoch, region)
                        if stacked_ps is None:
                            continue

                        if subj == 'all':
                            color = region_colors[region]
                        else:
                            color = 'C{}'.format(k)

                        plot_stacked_spectra(ax, stacked_ps, region, color=color, integrated=integrated, logy=logy, relative=relative)

                    plot_handles, plot_labels = ax.get_legend_handles_labels()
                    if len(plot_handles) > 0:
                        handles = plot_handles
                        labels = plot_labels
                    if i == 0:
                        ax.set_ylabel(y_label)

            if len(handles) > 0:
                fig.legend(handles, labels, loc='outside right center')

            save_spectra_plot(fig, subj, '{} by epoch {}'.format(plot_type, signal_type))

        # plot each region separately
        for subj in plot_subj:
            if subj == 'all':
                subj_regions = all_regions
            else:
                subj_regions = get_subj_regions(subj)

            fig, axs = plt.subplots(len(plot_tasks), len(subj_regions), figsize=(4*len(subj_regions), 4*len(plot_tasks)),
                                    layout='constrained', sharey=True)
            fig.suptitle('Regional {} for Subject {} by Region\n{}'.format(plot_title, subj, signal_label))

            axs = np.reshape(axs, (len(plot_tasks), len(subj_regions)))
            handles = []
            labels = []

            for i, region in enumerate(subj_regions):
                for j, task in enumerate(plot_tasks):
                    ax = axs[j,i]
                    ax.set_title('{}, {}'.format(region, plot_beh_names[task]))

                    for k, epoch in enumerate(plot_epochs):
                        stacked_ps = get_task_spectra(stacked_spectra, signal_type, subj, task, epoch, region)
                        if stacked_ps is None:
                            continue

                        plot_stacked_spectra(ax, stacked_ps, epoch, color='C{}'.format(k), integrated=integrated, logy=logy, relative=relative)

                    plot_handles, plot_labels = ax.get_legend_handles_labels()
                    if len(plot_handles) > 0:
                        handles = plot_handles
                        labels = plot_labels
                    if i == 0:
                        ax.set_ylabel(y_label)

            if len(handles) > 0:
                fig.legend(handles, labels, loc='outside right center')

            save_spectra_plot(fig, subj, '{} by region {}'.format(plot_type, signal_type))


# %% Calculate Coherence and Phase Angle between signals

recalculate = False
reprocess_sess_ids = []

signal_types = ['z_dff_iso_baseline_fband']
f_min = 0.005

filename = 'context_opcond_coherence_phase_data'
save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        coherence_phase_data = saved_data['coherence_phase_data']
        freqs = saved_data['freqs']
        recalculate = saved_data['f_min'] != f_min

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    coherence_phase_data = {subjid: {task: {} for task in tasks} for subjid in subj_ids}

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)
    region_pairs = get_region_pairs(subj_regions)

    if not subj_id in coherence_phase_data:
        coherence_phase_data[subj_id] = {task: {} for task in tasks}

    for task in tasks:

        if not subj_id in sess_ids:
            continue

        if not task in coherence_phase_data[subj_id]:
            coherence_phase_data[subj_id][task] = {}

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        for sess_id in subj_sess_ids:

            if (sess_id in coherence_phase_data[subj_id][task] and not sess_id in reprocess_sess_ids
                and all(signal_type in coherence_phase_data[subj_id][task][sess_id]
                        and all(e in coherence_phase_data[subj_id][task][sess_id][signal_type] for e in epochs)
                        for signal_type in signal_types)):
                continue

            if not sess_id in coherence_phase_data[subj_id][task] or sess_id in reprocess_sess_ids:
                coherence_phase_data[subj_id][task][sess_id] = {}

            fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                           baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t)
            fp_data = fp_data[subj_id][sess_id]
            t = fp_data['time']
            dt = fp_data['dec_info']['decimated_dt']

            print('Calculating coherence and phase for subject {} session {}:'.format(subj_id, sess_id))

            for signal_type in signal_types:
                start = time.perf_counter()

                if not signal_type in coherence_phase_data[subj_id][task][sess_id]:
                    coherence_phase_data[subj_id][task][sess_id][signal_type] = {}

                sess_signals = {}
                for region in subj_regions:
                    if (not region in fp_data['processed_signals']
                        or not signal_type in fp_data['processed_signals'][region]):
                        continue

                    signal = fp_data['processed_signals'][region][signal_type]
                    if np.any(np.isfinite(signal)):
                        sess_signals[region] = signal

                for epoch in epochs:
                    if epoch in coherence_phase_data[subj_id][task][sess_id][signal_type]:
                        continue

                    coherence_phase_data[subj_id][task][sess_id][signal_type][epoch] = {}

                    if epoch == 'All':
                        t_sel = np.full_like(t, True, dtype=bool)
                    else:
                        t_sel = epoch_t_labels[subj_id][task][sess_id] == epoch

                    for region_i, region_j in region_pairs:
                        if not region_i in sess_signals or not region_j in sess_signals:
                            continue

                        try:
                            freqs, coherence, phase = fp_utils.calc_coherence_phase(sess_signals[region_i], sess_signals[region_j],
                                                                                       dt, f_min=f_min, t_sel=t_sel)
                        except ValueError as err:
                            print('Could not calculate coherence and phase for subject {}, session {}, task {}, pair {} / {}, signal {}, epoch {}: {}'.format(
                                subj_id, sess_id, task, region_i, region_j, signal_type, epoch, err))
                            continue

                        # Phase is region_j minus region_i in radians; reversing the pair negates phase.
                        coherence_phase_data[subj_id][task][sess_id][signal_type][epoch][(region_i, region_j)] = {'coherence': coherence, 'phase': phase}

                print('  For {} in {:.1f} s'.format(signal_type, time.perf_counter()-start))

            with open(save_path, 'wb') as f:
                pickle.dump({'coherence_phase_data': coherence_phase_data,
                             'freqs': freqs,
                             'f_min': f_min},
                            f)


# %% Plot coherence and phase angle

save_plots = False
show_plots = True

plot_ind_subj = False
plot_comb_subj = True
plot_sep_tasks = False
plot_sep_epochs = True
plot_all_epoch = False
plot_by_epoch = True
plot_by_region = True
plot_by_pair = True
plot_bilateral = True
plot_band_avg = True

freq_range = [0, 10]
f_band_edges = np.concat([np.array([freq_range[0]]), 10**np.linspace(np.log10(0.1), np.log10(freq_range[1]), 25)])
f_bands = [[v1, v2] for v1, v2 in zip(f_band_edges[:-1], f_band_edges[1:])]

band_array = np.array(f_bands)
band_centers = band_array[:,0] + np.diff(band_array, axis=1)[:,0]/2

min_phase_coherence = 0 # increase to exclude weakly coherent frequencies from phase averages
ax_size = 3

plot_tasks = tasks.copy() if plot_sep_tasks else []
plot_tasks.append('all')

plot_epochs = epochs.copy() if plot_sep_epochs else ['All']
if plot_sep_epochs and not plot_all_epoch and 'All' in plot_epochs:
    plot_epochs.remove('All')

plot_subj = []
if plot_ind_subj:
    plot_subj.extend(subj_ids.copy())
if plot_comb_subj:
    plot_subj.append('all')

plot_signals = ['z_dff_iso_baseline_fband']

def average_frequency_band(values, band_freqs, circular=False):
    values = np.where(np.isfinite(values), values, np.nan)
    # valid_width = utils.nan_trapezoid(np.where(np.isfinite(values), 1., np.nan), band_freqs)
    # if not np.isfinite(valid_width) or valid_width <= 0:
    #     return np.nan

    # if circular:
    #     real = utils.nan_trapezoid(np.cos(values), band_freqs) / valid_width
    #     imag = utils.nan_trapezoid(np.sin(values), band_freqs) / valid_width
    #     return np.angle(real + 1j*imag) if np.hypot(real, imag) > 1e-12 else np.nan
    # else:
    #     return utils.nan_trapezoid(values, band_freqs) / valid_width

    if not np.any(np.isfinite(values)):
        return np.nan

    if circular:
        real = np.nanmean(np.cos(values))
        imag = np.nanmean(np.sin(values))
        return np.angle(real + 1j*imag) if np.hypot(real, imag) > 1e-12 else np.nan
    else:
        return np.nanmean(values)

def average_coherence_phase_bands(pair_data, unsigned_phase=False):
    coherence = pair_data['coherence']
    phase = np.where(np.isfinite(coherence) & (coherence > min_phase_coherence), pair_data['phase'], np.nan)
    if unsigned_phase:
        phase = np.abs(np.angle(np.exp(1j*phase)))

    band_coherence = []
    band_phase = []
    for band in f_bands:
        freq_sel = (freqs >= band[0]) & (freqs <= band[1])
        band_freqs = freqs[freq_sel]
        band_coherence.append(average_frequency_band(coherence[freq_sel], band_freqs))
        band_phase.append(average_frequency_band(phase[freq_sel], band_freqs, circular=not unsigned_phase))

    return {'coherence': np.array(band_coherence), 'phase': np.array(band_phase)}

def average_coherence_phase(pair_data, unsigned_phase=False):
    coherence = np.stack([d['coherence'] for d in pair_data], axis=0)
    phase = np.stack([d['phase'] for d in pair_data], axis=0)
    phase = np.where(np.isfinite(coherence) & (coherence > min_phase_coherence), phase, np.nan)
    if unsigned_phase:
        phase = np.abs(np.angle(np.exp(1j*phase)))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        coherence_avg = np.nanmean(coherence, axis=0)
        if unsigned_phase:
            phase_avg = np.nanmean(phase, axis=0)
        else:
            phase_vector = np.nanmean(np.exp(1j*phase), axis=0)
            phase_avg = np.where(np.abs(phase_vector) > 1e-12, np.angle(phase_vector), np.nan)

    return {'coherence': coherence_avg, 'phase': phase_avg}

def get_coherence_phase_summary(signal_type, subj, task, epoch, region_i, region_j, bilateral=False):
    summary_key = (signal_type, subj, task, epoch, region_i, region_j, bilateral)
    if summary_key in coherence_phase_summaries:
        return coherence_phase_summaries[summary_key]

    reg_mapping = get_subj_region_mapping([region_i, region_j])
    unsigned_phase = bilateral or reg_mapping[region_i] == reg_mapping[region_j]
    pair_data = []
    plot_pair = (region_i, region_j)
    reverse_pair = (region_j, region_i)
    pair_tasks = tasks if task == 'all' else [task]
    pair_subjects = subj_ids if subj == 'all' else [subj]
    stacked_data = stacked_region_coherence_phase if subj == 'all' or bilateral else stacked_coherence_phase

    for subj_id in pair_subjects:
        subj_pair_data = []
        for pair_task in pair_tasks:
            epoch_data = stacked_data[signal_type][subj_id][pair_task][epoch]
            if plot_pair in epoch_data:
                subj_pair_data.extend(epoch_data[plot_pair])
            elif reverse_pair in epoch_data:
                subj_pair_data.extend([{'coherence': d['coherence'], 'phase': -d['phase']} for d in epoch_data[reverse_pair]])

        if len(subj_pair_data) > 0:
            if subj == 'all':
                pair_data.append(average_coherence_phase(subj_pair_data, unsigned_phase=unsigned_phase))
            else:
                pair_data.extend(subj_pair_data)

    if len(pair_data) == 0:
        coherence_phase_summaries[summary_key] = None
        return None

    avg = average_coherence_phase(pair_data, unsigned_phase=unsigned_phase)
    avg['unsigned_phase'] = unsigned_phase
    coherence = np.stack([d['coherence'] for d in pair_data], axis=0)
    phase = np.stack([d['phase'] for d in pair_data], axis=0)
    phase = np.where(np.isfinite(coherence) & (coherence > min_phase_coherence), phase, np.nan)
    if unsigned_phase:
        phase_residuals = np.abs(np.angle(np.exp(1j*phase))) - avg['phase']
    else:
        # Angular residuals give errors around the circular mean without a jump at +/- pi.
        phase_residuals = np.angle(np.exp(1j*(phase - avg['phase'])))
    err = {'coherence': utils.stderr(coherence, axis=0), 'phase': utils.stderr(phase_residuals, axis=0)}
    coherence_phase_summaries[summary_key] = (avg, err)
    return avg, err

def unwrap_valid_phase(phase):
    unwrapped = np.full_like(phase, np.nan, dtype=float)
    valid_idxs = np.flatnonzero(np.isfinite(phase))
    for idxs in np.split(valid_idxs, np.flatnonzero(np.diff(valid_idxs) > 1)+1):
        if len(idxs) > 0:
            unwrapped[idxs] = np.unwrap(phase[idxs])
    return unwrapped

def plot_coherence_phase(ax, summary, metric, label, color):
    ax.set_xscale('log')
    ax.set_xlabel('Frequency Band Center (Hz)' if plot_band_avg else 'Frequency (Hz)')
    plot_utils.plot_dashlines(0, dir='h', ax=ax)

    # if metric == 'coherence':
    #     ax.set_ylim(-0.05, 1)

    if summary is None:
        return

    avg, err = summary
    plot_freqs = band_centers if plot_band_avg else freqs
    freq_sel = (plot_freqs > 0) & (plot_freqs >= freq_range[0]) & (plot_freqs <= freq_range[1])
    plot_avg = avg[metric][freq_sel]
    if metric == 'phase' and not avg['unsigned_phase']:
        plot_avg = unwrap_valid_phase(plot_avg)

    if np.any(np.isfinite(plot_avg)):
        line, _ = plot_utils.plot_shaded_error(plot_freqs[freq_sel], plot_avg, y_err=err[metric][freq_sel], ax=ax, label=label, color=color)
        # if plot_band_avg:
        #     line.set_marker('o')

def finish_coherence_phase_plot(fig, subj, plot_name, legend_title):
    handles = {}
    for ax in fig.axes:
        plot_handles, plot_labels = ax.get_legend_handles_labels()
        handles.update(zip(plot_labels, plot_handles))
    if len(handles) > 0:
        fig.legend(list(handles.values()), list(handles.keys()), loc='outside right center', title=legend_title)

    if save_plots:
        plot_name = '{} {}'.format('band averaged' if plot_band_avg else 'raw', plot_name)
        fpah.save_fig(fig, fpah.get_figure_save_path('Coherence and Phase', subj, plot_name), bbox_inches='tight')
    if not show_plots:
        plt.close(fig)

# Keep anatomical pairs for individual subjects and average bilateral pairs within each session for population plots.
stacked_coherence_phase = {sig: {s: {t: {e: {} for e in epochs} for t in tasks} for s in subj_ids} for sig in plot_signals}
stacked_region_coherence_phase = {sig: {s: {t: {e: {} for e in epochs} for t in tasks} for s in subj_ids} for sig in plot_signals}

for subj_id in subj_ids:
    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)

    for task in tasks:
        for sess_data in coherence_phase_data.get(subj_id, {}).get(task, {}).values():
            for signal_type in plot_signals:
                for epoch in epochs:
                    region_pair_data = {}
                    for pair, pair_data in sess_data.get(signal_type, {}).get(epoch, {}).items():
                        region_i, region_j = pair
                        if not region_i in reg_mapping or not region_j in reg_mapping:
                            continue

                        general_i, general_j = reg_mapping[region_i], reg_mapping[region_j]
                        if plot_band_avg:
                            pair_data = average_coherence_phase_bands(pair_data, unsigned_phase=general_i == general_j)
                        stacked_coherence_phase[signal_type][subj_id][task][epoch].setdefault(pair, []).append(pair_data)
                        if general_i == general_j:
                            side_i = implant_info[subj_id][region_i]['side']
                            side_j = implant_info[subj_id][region_j]['side']
                            if {side_i, side_j} != {'left', 'right'}:
                                continue
                            # Fold each bilateral phase before averaging so opposite orderings reinforce.
                            general_pair = (general_i, general_i)
                            general_data = {'coherence': pair_data['coherence'], 'phase': np.abs(np.angle(np.exp(1j*pair_data['phase'])))}
                        elif all_regions.index(general_i) < all_regions.index(general_j):
                            general_pair = (general_i, general_j)
                            general_data = pair_data
                        else:
                            general_pair = (general_j, general_i)
                            general_data = {'coherence': pair_data['coherence'], 'phase': -pair_data['phase']}
                        region_pair_data.setdefault(general_pair, []).append(general_data)

                    for pair, pair_data in region_pair_data.items():
                        stacked_region_coherence_phase[signal_type][subj_id][task][epoch].setdefault(pair, []).append(
                            average_coherence_phase(pair_data, unsigned_phase=pair[0] == pair[1]))

coherence_phase_summaries = {}

for signal_type in plot_signals:
    signal_title = fpah.get_signal_type_labels(signal_type)[0]

    for subj in plot_subj:
        subj_regions = all_regions if subj == 'all' else get_subj_regions(subj)
        n_regions = len(subj_regions)
        if n_regions == 0 or len(plot_epochs) == 0:
            continue

        colors = {r: region_colors[r] if subj == 'all' else 'C{}'.format(i) for i,r in enumerate(subj_regions)}
        bilat_subjects = subj_ids if subj == 'all' else [subj]
        plot_bilat_regions = [r for r in all_regions
                              if any((r,r) in stacked_region_coherence_phase[signal_type][s][t][e]
                                     for s in bilat_subjects for t in tasks for e in plot_epochs)]

        for metric, metric_title, y_label in [('coherence', 'Coherence', 'Magnitude-squared Coherence'),
                                             ('phase', 'Unwrapped Phase', 'Phase Difference (rad)')]:
            if plot_band_avg:
                metric_title = 'Band-averaged {}'.format(metric_title)
            metric_signal_title = '{}\nPhase = compared - primary'.format(signal_title) if metric == 'phase' else signal_title
            if plot_by_epoch and n_regions > 1:
                # Primary regions in rows, epochs in columns, compared regions as lines.
                for task in plot_tasks:
                    fig, axs = plt.subplots(n_regions, len(plot_epochs), squeeze=False, sharex=True, sharey=True,
                                            figsize=(ax_size*len(plot_epochs)+2, ax_size*n_regions), layout='constrained')
                    fig.suptitle('Regional {} for Subject {} in {} by Epoch\n{}'.format(metric_title, subj, plot_beh_names[task], metric_signal_title))

                    for i, region_i in enumerate(subj_regions):
                        for j, epoch in enumerate(plot_epochs):
                            ax = axs[i,j]
                            ax.set_title('{}, {}'.format(region_i, epoch))
                            for region_j in subj_regions:
                                if region_i == region_j:
                                    continue
                                summary = get_coherence_phase_summary(signal_type, subj, task, epoch, region_i, region_j)
                                plot_coherence_phase(ax, summary, metric, region_j, colors[region_j])
                            if j == 0:
                                ax.set_ylabel(y_label)

                    finish_coherence_phase_plot(fig, subj, '{} by epoch {} {}'.format(metric, task, signal_type), 'Compared Region')

            if plot_by_region and n_regions > 1:
                # Tasks in rows, primary regions in columns, compared regions as lines.
                for epoch in plot_epochs:
                    fig, axs = plt.subplots(len(plot_tasks), n_regions, squeeze=False, sharex=True, sharey=True,
                                            figsize=(ax_size*n_regions+2, ax_size*len(plot_tasks)), layout='constrained')
                    fig.suptitle('Regional {} for Subject {} during {} by Region\n{}'.format(metric_title, subj, epoch, metric_signal_title))

                    for i, task in enumerate(plot_tasks):
                        for j, region_i in enumerate(subj_regions):
                            ax = axs[i,j]
                            ax.set_title('{}, {}'.format(region_i, plot_beh_names[task]))
                            for region_j in subj_regions:
                                if region_i == region_j:
                                    continue
                                summary = get_coherence_phase_summary(signal_type, subj, task, epoch, region_i, region_j)
                                plot_coherence_phase(ax, summary, metric, region_j, colors[region_j])
                            if j == 0:
                                ax.set_ylabel(y_label)

                    finish_coherence_phase_plot(fig, subj, '{} by region {} {}'.format(metric, epoch, signal_type), 'Compared Region')

            if plot_by_pair and n_regions > 1:
                for task in (plot_tasks if plot_sep_epochs else ['all']):
                    if metric == 'phase':
                        n_rows, n_cols = n_regions, n_regions
                        plot_pairs = [(region_i, region_j) for region_i in subj_regions for region_j in subj_regions]
                    else:
                        plot_pairs = get_region_pairs(subj_regions)
                        n_cols = min(n_regions, len(plot_pairs))
                        n_rows = int(np.ceil(len(plot_pairs)/n_cols))

                    fig, axs = plt.subplots(n_rows, n_cols, squeeze=False, sharex=True, sharey=True,
                                            figsize=(ax_size*n_cols+2, ax_size*n_rows), layout='constrained')
                    fig.suptitle('Regional {} for Subject {} in {} by Pair\n{}'.format(metric_title, subj, plot_beh_names[task], metric_signal_title))

                    for i, ax in enumerate(axs.flat):
                        if i >= len(plot_pairs):
                            ax.set_axis_off()
                            continue
                        region_i, region_j = plot_pairs[i]
                        if region_i == region_j:
                            ax.set_axis_off()
                            continue

                        ax.set_title('{} vs {}'.format(region_i, region_j))
                        ax.set_ylabel(y_label)
                        ax.tick_params(axis='both', which='both', labelbottom=True, labelleft=True)
                        line_groups = plot_epochs if plot_sep_epochs else plot_tasks
                        for j, group in enumerate(line_groups):
                            pair_task = task if plot_sep_epochs else group
                            pair_epoch = group if plot_sep_epochs else 'All'
                            label = group if plot_sep_epochs else plot_beh_names[group]
                            summary = get_coherence_phase_summary(signal_type, subj, pair_task, pair_epoch, region_i, region_j)
                            plot_coherence_phase(ax, summary, metric, label, 'C{}'.format(j))

                    finish_coherence_phase_plot(fig, subj, '{} by pair {} {}'.format(metric, task, signal_type),
                                                'Epoch' if plot_sep_epochs else 'Task')

            if plot_bilateral and len(plot_bilat_regions) > 0:
                bilat_metric_title = 'Unsigned Phase Separation' if metric == 'phase' else metric_title
                if plot_band_avg and metric == 'phase':
                    bilat_metric_title = 'Band-averaged {}'.format(bilat_metric_title)
                bilat_y_label = 'Phase Separation (rad)' if metric == 'phase' else y_label
                if plot_sep_epochs:
                    # Tasks in rows, bilateral regions in columns, epochs as lines.
                    fig, axs = plt.subplots(len(plot_tasks), len(plot_bilat_regions), squeeze=False, sharex=True, sharey=True,
                                            figsize=(ax_size*len(plot_bilat_regions)+2, ax_size*len(plot_tasks)), layout='constrained')
                    fig.suptitle('Bilateral {} for Subject {} by Region\n{}'.format(bilat_metric_title, subj, signal_title))

                    for i, task in enumerate(plot_tasks):
                        for j, region in enumerate(plot_bilat_regions):
                            ax = axs[i,j]
                            ax.set_title('{}, {}'.format(region, plot_beh_names[task]))
                            for k, epoch in enumerate(plot_epochs):
                                summary = get_coherence_phase_summary(signal_type, subj, task, epoch, region, region, bilateral=True)
                                plot_coherence_phase(ax, summary, metric, epoch, 'C{}'.format(k))
                            if j == 0:
                                ax.set_ylabel(bilat_y_label)
                            if metric == 'phase':
                                ax.set_ylim(0, np.pi)

                    finish_coherence_phase_plot(fig, subj, 'bilateral {} by region {}'.format(metric, signal_type), 'Epoch')

                    # Tasks in rows, epochs in columns, bilateral regions as lines.
                    fig, axs = plt.subplots(len(plot_tasks), len(plot_epochs), squeeze=False, sharex=True, sharey=True,
                                            figsize=(ax_size*len(plot_epochs)+2, ax_size*len(plot_tasks)), layout='constrained')
                    fig.suptitle('Bilateral {} for Subject {} by Epoch\n{}'.format(bilat_metric_title, subj, signal_title))

                    for i, task in enumerate(plot_tasks):
                        for j, epoch in enumerate(plot_epochs):
                            ax = axs[i,j]
                            ax.set_title('{}, {}'.format(plot_beh_names[task], epoch))
                            for region in plot_bilat_regions:
                                summary = get_coherence_phase_summary(signal_type, subj, task, epoch, region, region, bilateral=True)
                                plot_coherence_phase(ax, summary, metric, region, region_colors[region])
                            if j == 0:
                                ax.set_ylabel(bilat_y_label)
                            if metric == 'phase':
                                ax.set_ylim(0, np.pi)

                    finish_coherence_phase_plot(fig, subj, 'bilateral {} by epoch {}'.format(metric, signal_type), 'Region')

                else:
                    fig, axs = plt.subplots(1, len(plot_tasks), squeeze=False, sharex=True, sharey=True,
                                            figsize=(ax_size*len(plot_tasks)+2, ax_size), layout='constrained')
                    fig.suptitle('Bilateral {} for Subject {}\n{}'.format(bilat_metric_title, subj, signal_title))

                    for i, task in enumerate(plot_tasks):
                        ax = axs[0,i]
                        ax.set_title(plot_beh_names[task])
                        for region in plot_bilat_regions:
                            summary = get_coherence_phase_summary(signal_type, subj, task, 'All', region, region, bilateral=True)
                            plot_coherence_phase(ax, summary, metric, region, region_colors[region])
                        if i == 0:
                            ax.set_ylabel(bilat_y_label)
                        if metric == 'phase':
                            ax.set_ylim(0, np.pi)

                    finish_coherence_phase_plot(fig, subj, 'bilateral {} {}'.format(metric, signal_type), 'Region')

if show_plots:
    plt.show()



# %% Estimate auto-correlation timescales by subject

# Will use the dominant decay timescales calculated with an AR(2) process. For real roots, this will be the largest timescale,
# for complex roots, this will be the magnitude of the root.

plot_fits = False

region_lags = {'PL': 12, 'NAc': 6, 'DMS': 2, 'DLS': 2, 'TS': 2}
region_ar_lags = {'PL': 4, 'NAc': 0.5, 'DMS': 0.2, 'DLS': 0.2, 'TS': 0.2}

recalculate = False
recalculate_ar_params = False
reprocess_sess_ids = []
reprocess_reg = []

signal_type = 'dff_iso_baseline_fband'

filename = 'context_opcond_autocorr_data'
save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        auto_corrs = saved_data['auto_corrs']
        auto_corr_taus = saved_data['auto_corr_taus']
        auto_corr_lags = saved_data['auto_corr_lags']

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    auto_corrs = {subjid: {task: {} for task in tasks} for subjid in subj_ids}
    auto_corr_taus = {subjid: {task: {} for task in tasks} for subjid in subj_ids}
    auto_corr_lags = {}

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)

    subj_reprocess_reg = [s for s in subj_regions if reg_mapping[s] in reprocess_reg]

    if not subj_id in auto_corrs:
        auto_corrs[subj_id] = {task: {} for task in tasks}
        auto_corr_taus[subj_id] = {task: {} for task in tasks}

    for task in tasks:

        if not subj_id in sess_ids:
            continue

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        for sess_id in subj_sess_ids:

            if (sess_id in auto_corrs[subj_id][task] and not sess_id in reprocess_sess_ids
                and len(subj_reprocess_reg) == 0 and not recalculate_ar_params):
                continue

            if sess_id not in auto_corrs[subj_id][task]:
                auto_corrs[subj_id][task][sess_id] = {}
                auto_corr_taus[subj_id][task][sess_id] = {}

            fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                           baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t)
            fp_data = fp_data[subj_id][sess_id]
            t = fp_data['time']
            dt = fp_data['dec_info']['decimated_dt']

            print('Calculating auto-correlation timescales for subject {} session {}'.format(subj_id, sess_id))

            if plot_fits:
                fig, axs = plt.subplots(len(epochs), len(subj_regions), figsize=(5*len(subj_regions),4*len(epochs)))
                fig.suptitle('Subject {}, Session {}'.format(subj_id, sess_id))

            for i, region in enumerate(subj_regions):
                if not region in fp_data['processed_signals'] or (region in auto_corrs[subj_id][task][sess_id]
                                                                  and not region in subj_reprocess_reg
                                                                  and not recalculate_ar_params):
                    continue
                signal = fp_data['processed_signals'][region][signal_type]
                sn = fp_utils.get_ar_noise(signal)

                if region not in auto_corrs[subj_id][task][sess_id]:
                    auto_corrs[subj_id][task][sess_id][region] = {}
                    auto_corr_taus[subj_id][task][sess_id][region] = {}

                if all(np.isnan(signal)):
                    continue

                for j, e in enumerate(epochs):

                    if e == 'All':
                        t_sel = np.full_like(t, True, dtype=bool)
                    else:
                        t_sel = epoch_t_labels[subj_id][task][sess_id] == e

                    if e in auto_corrs[subj_id][task][sess_id][region]:
                        auto_corr = auto_corrs[subj_id][task][sess_id][region][e]
                        corr_lags = auto_corr_lags[region]
                    else:
                        auto_corr, corr_lags = fp_utils.correlate(signal, signal, dt, neg_lag=0, pos_lag=region_lags[reg_mapping[region]], t_sel=t_sel)

                    if all(np.isnan(auto_corr)):
                        continue

                    # calculate auto-regressive decay timescale
                    ar_lags = int(region_ar_lags[reg_mapping[region]] / dt)
                    g_ar1 = fp_utils.get_acf_ar_params(auto_corr, corr_lags, 1, ar_lags, sn=sn)
                    ar1_mode = fp_utils.get_ar_modes(g_ar1, dt)[0]
                    g_ar2 = fp_utils.get_acf_ar_params(auto_corr, corr_lags, 2, ar_lags, sn=sn)
                    ar2_modes = fp_utils.get_ar_modes(g_ar2, dt)
                    max_ar2_mode = {'tau': 0}
                    for m in ar2_modes:
                        if m['tau'] > max_ar2_mode['tau']:
                            max_ar2_mode = m

                    auto_corrs[subj_id][task][sess_id][region][e] = auto_corr
                    auto_corr_taus[subj_id][task][sess_id][region][e] = {'tau': max_ar2_mode['tau'],
                                                                         'freq': max_ar2_mode['freq'],
                                                                         'tau_ar1': ar1_mode['tau']}
                    auto_corr_lags[region] = corr_lags

                    if plot_fits:
                        ax = axs[j,i]
                        ax.set_title('{}, {}'.format(region, e))
                        plot_utils.plot_dashlines(0, dir='h', ax=ax)
                        ax.plot(corr_lags, auto_corr, label='Autocorr')

                        ar2_autocorr = fp_utils.simulate_ar_acf(g_ar2, len(corr_lags)-1)
                        ar2to1_autocorr = fp_utils.simulate_ar_acf([max_ar2_mode['mag']], len(corr_lags)-1)

                        ax.plot(corr_lags, ar2_autocorr, label='Full AR(2)')
                        ax.plot(corr_lags, ar2to1_autocorr, label='AR(2) Tau')

                        ax.legend()

            if plot_fits:
                plt.show()

            with open(save_path, 'wb') as f:
                pickle.dump({'auto_corrs': auto_corrs,
                             'auto_corr_taus': auto_corr_taus,
                             'auto_corr_lags': auto_corr_lags},
                            f)

# Construct pandas dataframe of the taus and find the mean and median values
rows = []

for subj_id, subj_dict in auto_corr_taus.items():
    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)
    for task, task_dict in subj_dict.items():
        for sess_id, sess_dict in task_dict.items():
            trial_data = loc_db.get_behavior_data(sess_id)
            for region, region_dict in sess_dict.items():
                for epoch, params in region_dict.items():
                    rows.append({
                        'subj_id': subj_id,
                        'task': task,
                        'sess_id': sess_id,
                        'region': region,
                        'general_region': reg_mapping[region],
                        'epoch': epoch,
                        'tau': params['tau'],
                        'freq': params['freq'],
                        'tau_ar1': params['tau_ar1'],
                        'n_trials': len(trial_data),
                        'n_rewards': np.sum(trial_data['rewarded'])
                    })

auto_corrs_df = pd.DataFrame(rows)
auto_corrs_df['log_tau'] = auto_corrs_df['tau'].apply(lambda t: np.log(t))
auto_corrs_df['log_tau_ar1'] = auto_corrs_df['tau_ar1'].apply(lambda t: np.log(t))

# average across duplicate regions per session
norm_auto_corrs = auto_corrs_df.groupby(['subj_id', 'sess_id', 'general_region', 'epoch'])[['log_tau', 'freq', 'log_tau_ar1']].agg('mean').reset_index()
norm_auto_corrs['tau'] = norm_auto_corrs['log_tau'].apply(lambda t: np.exp(t))
norm_auto_corrs['tau_ar1'] = norm_auto_corrs['log_tau_ar1'].apply(lambda t: np.exp(t))

norm_auto_corrs_task = auto_corrs_df.groupby(['subj_id', 'sess_id', 'general_region', 'epoch', 'task'])[['log_tau', 'freq']].agg('mean').reset_index()
norm_auto_corrs_task['tau'] = norm_auto_corrs_task['log_tau'].apply(lambda t: np.exp(t))

avg_params_task = auto_corrs_df.groupby(['subj_id', 'region', 'task', 'epoch'])[['log_tau', 'freq']].agg(['median', 'mean']).reset_index()
avg_params_task = avg_params_task.rename(columns={'log_tau': 'tau'}, level=0)
avg_params_task.loc[:,('tau','median')] = avg_params_task.loc[:,('tau','median')].apply(lambda t: np.exp(t))
avg_params_task.loc[:,('tau','mean')] = avg_params_task.loc[:,('tau','mean')].apply(lambda t: np.exp(t))

avg_params_all = auto_corrs_df.groupby(['subj_id', 'region', 'epoch'])[['log_tau', 'freq']].agg(['median', 'mean']).reset_index()
avg_params_all = avg_params_all.rename(columns={'log_tau': 'tau'}, level=0)
avg_params_all.loc[:,('tau','median')] = avg_params_all.loc[:,('tau','median')].apply(lambda t: np.exp(t))
avg_params_all.loc[:,('tau','mean')] = avg_params_all.loc[:,('tau','mean')].apply(lambda t: np.exp(t))

# %% Plot autocorrelation taus

melt_autocorr_df = auto_corrs_df.melt(['subj_id', 'region', 'general_region', 'task', 'epoch'], ['tau', 'freq', 'tau_ar1'], 'param')

all_epoch_autocorr = melt_autocorr_df[melt_autocorr_df['epoch'] == 'All']

# scatter plot of all subjects by general region colored by task
p = sb.catplot(all_epoch_autocorr, x='subj_id', y='value', hue='task', col='general_region',
               col_order=all_regions, row='param', dodge=True, sharex=False, sharey='row', height=4, aspect=1)
axs = p.axes
for i in range(axs.shape[1]):
    axs[0,i].set_yscale('log')
    axs[0,i].set_title('{}, Decay Tau'.format(all_regions[i]))
    axs[1,i].set_title('{}, Decay Freq'.format(all_regions[i]))
axs[0,0].set_ylabel('Decay Tau (s)')
axs[1,0].set_ylabel('Decay Freq (Hz)')

# boxplot of average over all subjects
fig, axs = plt.subplots(len(epochs), 2, layout='constrained', figsize=(8,4*len(epochs)))
for i, e in enumerate(epochs):
    epoch_autocorrs = norm_auto_corrs[norm_auto_corrs['epoch'] == e]
    sb.boxplot(epoch_autocorrs, x='general_region', y='tau', order=all_regions, ax=axs[i,0],
               hue='general_region', palette=region_colors, whis=(2.5, 97.5), log_scale=(False, True), showfliers=False)
    sb.boxplot(epoch_autocorrs, x='general_region', y='freq', order=all_regions, ax=axs[i,1],
               hue='general_region', palette=region_colors, whis=(2.5, 97.5), showfliers=False)

    axs[i,0].set_title('Taus, {}'.format(e))
    axs[i,0].set_ylabel('Tau (s)')
    axs[i,0].set_xlabel('Region')
    axs[i,1].set_title('Freqs, {}'.format(e))
    axs[i,1].set_ylabel('Freq (Hz)')
    axs[i,1].set_xlabel('Region')

fig.suptitle('Dominant AR(2) Modes, All Subjects, By Epoch')

fig, ax = plt.subplots(1,1, layout='constrained')
all_epoch_autocorr = norm_auto_corrs[norm_auto_corrs['epoch'] == 'All']
p = sb.boxplot(all_epoch_autocorr, x='general_region', y='tau_ar1', order=all_regions, ax=ax,
           hue='general_region', palette=region_colors, log_scale=(False, True), whis=(2.5, 97.5), showfliers=False)
ax = p.axes
ax.set_ylabel('Decay Tau (s)')
ax.set_xlabel('Region')

# boxplot of average over all subjects
fig, axs = plt.subplots(len(all_regions), 2, layout='constrained', figsize=(10,4*len(epochs)))
for i, r in enumerate(all_regions):
    region_autocorrs = norm_auto_corrs_task[norm_auto_corrs_task['general_region'] == r]
    sb.boxplot(region_autocorrs, x='epoch', y='tau', hue='task', order=epochs, ax=axs[i,0], whis=(2.5, 97.5), log_scale=(False, True))
    sb.boxplot(region_autocorrs, x='epoch', y='freq', hue='task', order=epochs, ax=axs[i,1], whis=(2.5, 97.5))

    axs[i,0].set_title('Taus, {}'.format(r))
    axs[i,0].set_ylabel('Tau (s)')
    axs[i,0].set_xlabel('Region')
    axs[i,0].set_xticklabels(axs[i,0].get_xticklabels(), rotation=45, ha='right')
    axs[i,1].set_title('Freqs, {}'.format(r))
    axs[i,1].set_ylabel('Freq (Hz)')
    axs[i,1].set_xlabel('Region')
    axs[i,1].set_xticklabels(axs[i,0].get_xticklabels(), rotation=45, ha='right')

    axs[i,1].legend()
    handles, labels = axs[i,1].get_legend_handles_labels()
    axs[i,1].legend().remove()

fig.legend(handles, labels, loc='outside right center')

fig.suptitle('Dominant AR(2) Modes, All Subjects, By Region')

# %% stack auto-correlations by epoch
stacked_autocorrs = {s: {t: {e: {r: [] for r in get_subj_regions(s)} for e in epochs} for t in tasks} for s in subj_ids}
stacked_autocorrs['all'] = {t: {e: {r: [] for r in all_regions} for e in epochs} for t in tasks}

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)
    subj_unique_regions = np.unique(list(reg_mapping.values()))

    for task in tasks:

        if not subj_id in sess_ids:
            continue

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        for sess_id in subj_sess_ids:
            for e in epochs:

                all_region_autocorrs = {r: [] for r in subj_unique_regions}

                for region in subj_regions:
                    if not region in auto_corrs[subj_id][task][sess_id] or not e in auto_corrs[subj_id][task][sess_id][region]:
                        continue

                    sess_reg_ac = auto_corrs[subj_id][task][sess_id][region][e]

                    stacked_autocorrs[subj_id][task][e][region].append(sess_reg_ac)
                    all_region_autocorrs[reg_mapping[region]].append(sess_reg_ac)

                for region in subj_unique_regions:
                    if len(all_region_autocorrs[region]) > 0:
                        avg_autocorr = np.nanmean(np.stack(all_region_autocorrs[region], axis=0), axis=0)
                        stacked_autocorrs['all'][task][e][region].append(avg_autocorr)

# %% plot autocorrelations
plot_ind_subj = False

plot_lim = 2
reg_plot_lim = {'PL': 6, 'NAc': 3, 'DMS': 1, 'DLS': 1, 'TS': 1}
plot_sep_tasks = True
plot_tasks = tasks.copy() if plot_sep_tasks else []
plot_tasks.append('all')

plot_sep_epochs = True
plot_all_epoch = False
plot_epochs = epochs.copy() if plot_sep_epochs else ['All']
if not plot_all_epoch:
    plot_epochs.remove('All')

plot_subj = []
if plot_ind_subj:
    plot_subj.extend(subj_ids.copy())
plot_subj.append('all')

# plot each epoch separately
for subj in plot_subj:
    if subj == 'all':
        subj_regions = all_regions
    else:
        subj_regions = get_subj_regions(subj)
    reg_mapping = get_subj_region_mapping(subj_regions)

    fig, axs = plt.subplots(len(plot_tasks), len(plot_epochs), figsize=(4*len(plot_epochs), 4*len(plot_tasks)),
                            layout='constrained', sharey=True)
    fig.suptitle('Regional Autocorrelations for Subject {} by Epoch'.format(subj))

    axs = np.reshape(axs, (len(plot_tasks), len(plot_epochs)))

    for i, epoch in enumerate(plot_epochs):
        for j, task in enumerate(plot_tasks):
            ax = axs[j,i]
            ax.set_title('{}, {}'.format(plot_beh_names[task], epoch))
            plot_utils.plot_dashlines(0, dir='h', ax=ax)

            for k, region in enumerate(subj_regions):
                region_lags = auto_corr_lags[reg_mapping[region]]
                t_sel = region_lags < plot_lim

                if task == 'all':
                    stacked_acs = np.vstack([np.stack(stacked_autocorrs[subj][t][epoch][region], axis=0) for t in tasks])
                else:
                    stacked_acs = np.stack(stacked_autocorrs[subj][task][epoch][region], axis=0)

                if subj == 'all':
                    color = region_colors[region]
                else:
                    color = 'C{}'.format(k)

                plot_utils.plot_psth(region_lags[t_sel], np.nanmean(stacked_acs, axis=0)[t_sel],
                                     utils.stderr(stacked_acs, axis=0)[t_sel], ax, plot_x0=False, label=region, color=color)

            ax.legend()
            handles, labels = ax.get_legend_handles_labels()
            ax.legend().remove()
            ax.set_xlabel('Time lag (s)')
            if i == 0:
                ax.set_ylabel('Pearson r')

    fig.legend(handles, labels, loc='outside right center')

# plot each region separately
for subj in plot_subj:
    if subj == 'all':
        subj_regions = all_regions
    else:
        subj_regions = get_subj_regions(subj)
    reg_mapping = get_subj_region_mapping(subj_regions)

    fig, axs = plt.subplots(len(plot_tasks), len(subj_regions), figsize=(4*len(subj_regions), 4*len(plot_tasks)),
                            layout='constrained', sharey=True)
    fig.suptitle('Regional Autocorrelations for Subject {} by Region'.format(subj))

    axs = np.reshape(axs, (len(plot_tasks), len(subj_regions)))

    for i, region in enumerate(subj_regions):
        region_lags = auto_corr_lags[reg_mapping[region]]
        t_sel = region_lags < reg_plot_lim[reg_mapping[region]]

        for j, task in enumerate(plot_tasks):
            ax = axs[j,i]
            ax.set_title('{}, {}'.format(region, plot_beh_names[task]))
            plot_utils.plot_dashlines(0, dir='h', ax=ax)

            for k, epoch in enumerate(plot_epochs):

                if task == 'all':
                    stacked_acs = np.vstack([np.stack(stacked_autocorrs[subj][t][epoch][region], axis=0) for t in tasks])
                else:
                    stacked_acs = np.stack(stacked_autocorrs[subj][task][epoch][region], axis=0)

                plot_utils.plot_psth(region_lags[t_sel], np.nanmean(stacked_acs, axis=0)[t_sel],
                                     utils.stderr(stacked_acs, axis=0)[t_sel], ax, plot_x0=False, label=epoch)

            ax.legend()
            handles, labels = ax.get_legend_handles_labels()
            ax.legend().remove()
            ax.set_xlabel('Time lag (s)')
            if i == 0:
                ax.set_ylabel('Pearson r')

    fig.legend(handles, labels, loc='outside right center')

# %% Compute cross-correlations

recalculate = False
reprocess_sess_ids = []

signal_types = ['dff_iso_baseline_fband'] # 'z_dff_iso_baseline'
region_lpf = {'PL': 4, 'NAc': 6, 'DMS': 8, 'DLS': 8, 'TS': 8}
max_lags = {'raw': 4, 'filt': 1}
dec = 1

filename = 'context_opcond_xcorr_data'
save_path = path.join(utils.get_user_home(), 'db_data', filename+'.pkl')

if path.exists(save_path) and not recalculate:
    with open(save_path, 'rb') as f:
        saved_data = pickle.load(f)
        x_corrs = saved_data['x_corrs']
        x_corr_metadata = saved_data['metadata']
        x_corr_regions = x_corr_metadata['regions']
        corr_lags = x_corr_metadata['corr_lags']

        recalculate = x_corr_metadata['max_lags'] != max_lags or x_corr_metadata['dec'] != dec

elif not path.exists(save_path):
    recalculate = True

if recalculate:
    x_corrs = {subjid: {task: {} for task in tasks} for subjid in subj_ids}
    x_corr_regions = {}

# get dt information to calculate the number of timesteps in the xcorr results
tmp_subj = list(sess_ids.keys())[0]
tmp_sess = sess_ids[tmp_subj][0]
dt = loc_db.get_sess_fp_data([tmp_sess])['fp_data'][tmp_subj][tmp_sess]['dec_info']['decimated_dt']
dec_dt = dt*dec

corr_lags = {}
for s in source_types:
    lag = utils.convert_to_multiple(max_lags[s], dec_dt)
    corr_lags[s] = np.arange(-int(np.round(lag/dec_dt)), int(np.round(lag/dec_dt))+1)*dec_dt

for subj_id in subj_ids:

    subj_regions = get_subj_regions(subj_id)
    reg_mapping = get_subj_region_mapping(subj_regions)
    x_corr_regions[subj_id] = subj_regions
    n_regions = len(subj_regions)

    if not subj_id in x_corrs:
        x_corrs[subj_id] = {task: {} for task in tasks}

    for task in tasks:

        if not subj_id in sess_ids:
            continue

        subj_sess_ids = [s for s in sess_ids[subj_id] if s not in fpah.__sess_ignore]

        for sess_id in subj_sess_ids:

            if sess_id in x_corrs[subj_id][task] and all(s in x_corrs[subj_id][task][sess_id].keys() for s in signal_types):
                continue

            if not sess_id in x_corrs[subj_id][task]:
                x_corrs[subj_id][task][sess_id] = {}

            fp_data, _ = fpah.load_fp_data(loc_db, {subj_id: [sess_id]}, traditional_fit=traditional_fit, baseline_iso_fit=baseline_iso_fit,
                                           baseline_band_iso_fit=baseline_band_iso_fit, band_iso_fit=band_iso_fit, tilt_t=tilt_t)
            fp_data = fp_data[subj_id][sess_id]
            t = fp_data['time']

            print('Calculating cross-correlation for subject {} session {}:'.format(subj_id, sess_id))

            for signal_type in signal_types:
                if not signal_type in x_corrs[subj_id][task][sess_id]:
                    x_corrs[subj_id][task][sess_id][signal_type] = {}

                for source in source_types:
                    start = time.perf_counter()

                    if not source in x_corrs[subj_id][task][sess_id][signal_type]:
                        x_corrs[subj_id][task][sess_id][signal_type][source] = {}

                    sess_signals = {}

                    for region in fp_data['processed_signals']:
                        raw_signal = fp_data['processed_signals'][region][signal_type]
                        if all(np.isnan(raw_signal)):
                            continue

                        if source == 'filt':
                            # perform deconvolution
                            filt_signal = fp_utils.filter_signal(raw_signal, region_lpf[reg_mapping[region]], 1/dt)
                            dec_filt_signal, dec_t = fp_utils.decimate(filt_signal, t, dec, dt=dt)

                            deconv_tau = avg_params_all.loc[(avg_params_all['subj_id'] == subj_id) & (avg_params_all['region'] == region) & (avg_params_all['epoch'] == 'All'),
                                                            ('tau','mean')]
                            deconv_params = fp_utils.get_ar_params_from_modes({'tau': deconv_tau, 'freq': 0}, dec_dt)

                            sess_signals[region] = fp_utils.extract_ar_source(dec_filt_signal, deconv_params)

                        else:
                            dec_signal, dec_t = fp_utils.decimate(raw_signal, t, dec, dt=dt)
                            sess_signals[region] = dec_signal

                    for epoch in epochs:
                        if epoch in x_corrs[subj_id][task][sess_id][signal_type][source] and not sess_id in reprocess_sess_ids:
                            continue
                        else:
                            x_corrs[subj_id][task][sess_id][signal_type][source][epoch] = np.full((n_regions, n_regions, len(corr_lags[source])), np.nan, dtype=float)

                        if epoch == 'All':
                            t_sel = np.full_like(dec_t, True, dtype=bool)
                        else:
                            dec_labels = decimate_epoch_labels(epoch_t_labels[subj_id][task][sess_id], dec)
                            t_sel = dec_labels == epoch

                        for reg_i, region_i in enumerate(subj_regions):
                            if not region_i in sess_signals or all(np.isnan(sess_signals[region_i])):
                                continue

                            signal_i = sess_signals[region_i]

                            for reg_j in np.arange(reg_i, n_regions):
                                region_j = subj_regions[reg_j]
                                if not region_j in sess_signals or all(np.isnan(sess_signals[region_j])):
                                    continue

                                signal_j = sess_signals[region_j]

                                xcorr, _ = fp_utils.correlate(signal_i, signal_j, dec_dt, neg_lag=max_lags[source], pos_lag=max_lags[source], t_sel=t_sel)

                                x_corrs[subj_id][task][sess_id][signal_type][source][epoch][reg_i, reg_j, :] = xcorr
                                if reg_i != reg_j:
                                    x_corrs[subj_id][task][sess_id][signal_type][source][epoch][reg_j, reg_i, :] = np.flip(xcorr)

                    print('  For {} signals in {:.1f} s'.format(source, time.perf_counter()-start))

            with open(save_path, 'wb') as f:
                pickle.dump({'x_corrs': x_corrs,
                             'metadata': {'regions': x_corr_regions,
                                          'max_lags': max_lags,
                                          'corr_lags': corr_lags,
                                          'dec': dec}},
                            f)


# %% Plot cross-correlations

plot_lags = {'raw': 1, 'filt': 1}
t_sels = {s: np.abs(corr_lags[s]) <= plot_lags[s] for s in source_types}

plot_sep_tasks = False
plot_sep_epochs = True
plot_all_epoch = False
plot_ind_subj = False
plot_comb_subj = True
plot_filt = False
plot_diag = False

ax_size = 3

plot_tasks = []
if plot_sep_tasks:
    plot_tasks.extend(tasks.copy())

plot_tasks.append('all')

plot_epochs = epochs.copy() if plot_sep_epochs else ['All']
if not plot_all_epoch:
    plot_epochs.remove('All')

plot_source_types = source_types if plot_filt else ['raw']

if plot_comb_subj:
    comb_xcorr = {t: {s: {st: {e: [] for e in epochs} for st in plot_source_types} for s in signal_types} for t in tasks}
    comb_xcorr_weights = {t: {s: {st: {e: [] for e in epochs} for st in plot_source_types} for s in signal_types} for t in tasks}

for subj_id in subj_ids:

    subj_regions = x_corr_regions[subj_id]
    sorted_regions = sort_subj_regions(subj_regions)
    sorted_region_idxs = [subj_regions.index(r) for r in sorted_regions]

    n_regions = len(subj_regions)
    implant_side_info = implant_info[subj_id]

    # stack across subjects
    if plot_comb_subj:
        for task in tasks:

            if len(x_corrs[subj_id][task]) == 0:
                continue

            for signal_type in signal_types:

                # stack by session across regions
                if plot_comb_subj and task != 'all':

                    for s in x_corrs[subj_id][task].keys():
                        for source in plot_source_types:
                            for e in epochs:
                                sess_xcorr = x_corrs[subj_id][task][s][signal_type][source][e]

                                # get mapping of subject regions to all regions order
                                all_region_idx_mapping = fpah.get_region_idx_mapping(subj_regions, all_regions)
                                dup_counts = fpah.count_corr_pairs(subj_regions, all_regions)

                                if all([v == 1 for v in dup_counts.values()]):
                                    # if no duplicates, can simply use indexing
                                    sess_comb_xcorr = np.full((len(all_regions), len(all_regions), len(corr_lags[source])), np.nan)
                                    sess_comb_xcorr[np.ix_(all_region_idx_mapping, all_region_idx_mapping, np.arange(len(corr_lags[source])))] = sess_xcorr

                                    comb_xcorr[task][signal_type][source][e].append(sess_comb_xcorr)

                                    weights = np.ones_like(sess_comb_xcorr)
                                    weights[np.isnan(sess_comb_xcorr)] = np.nan
                                    comb_xcorr_weights[task][signal_type][source][e].append(weights)
                                else:
                                    # add each duplicate pair separately
                                    for subj_i, map_i in enumerate(all_region_idx_mapping):
                                        for subj_j, map_j in enumerate(all_region_idx_mapping):
                                            # only do each cross-regional comparison once
                                            if subj_j < subj_i:
                                                continue
                                            # don't add bilateral cross-correlations of the same region as auto-correlations
                                            if map_i == map_j and subj_i != subj_j:
                                                continue

                                            sess_comb_xcorr = np.full((len(all_regions), len(all_regions), len(corr_lags[source])), np.nan)
                                            sess_comb_xcorr[map_i,map_j,:] = sess_xcorr[subj_i,subj_j,:]
                                            if map_i != map_j:
                                                sess_comb_xcorr[map_j,map_i,:] = sess_xcorr[subj_j,subj_i,:]

                                            comb_xcorr[task][signal_type][source][e].append(sess_comb_xcorr)

                                            dup_key = tuple(sorted([map_i,map_j]))
                                            weights = np.full_like(sess_comb_xcorr, 1/dup_counts[dup_key])
                                            weights[np.isnan(sess_comb_xcorr)] = np.nan
                                            comb_xcorr_weights[task][signal_type][source][e].append(weights)

    # plot individual subject averages
    if plot_ind_subj:
        for source in plot_source_types:
            t_sel = t_sels[source]
            plot_corr_lags = corr_lags[source]

            if plot_sep_epochs:
                # if plotting separate epochs, plot them on the same axis per task
                for task in plot_tasks:
                    for signal_type in signal_types:

                        signal_title, _ = fpah.get_signal_type_labels(signal_type)

                        fig, axs = plt.subplots(n_regions, n_regions, sharex=True, sharey=True, figsize=(ax_size*n_regions+2, ax_size*n_regions), layout='constrained')
                        fig.suptitle('{} Regional Cross-correlation for Subject {} in {}. (- first leading, + first lagging)\n{}'.format(source_type_labels[source], subj_id, plot_beh_names[task], signal_title))

                        for reg_i in range(n_regions):
                            sorted_i = sorted_region_idxs[reg_i]
                            for reg_j in range(n_regions):
                                sorted_j = sorted_region_idxs[reg_j]

                                ax = axs[reg_i, reg_j]

                                if not plot_diag and reg_j == reg_i:
                                    ax.set_axis_off()
                                    continue

                                plot_utils.plot_dashlines(0, dir='h', ax=ax)
                                plot_utils.plot_dashlines(0, dir='v', ax=ax)

                                for e in plot_epochs:
                                    if task == 'all':
                                        sess_corrs = np.hstack([np.stack([x_corrs[subj_id][t][s][signal_type][source][e][sorted_i, sorted_j, :] for s in x_corrs[subj_id][t].keys()], axis=1) for t in tasks if len(x_corrs[subj_id][t]) > 0])
                                    else:
                                        sess_corrs = np.stack([x_corrs[subj_id][task][s][signal_type][source][e][sorted_i, sorted_j, :] for s in x_corrs[subj_id][task].keys()], axis=1)

                                    plot_utils.plot_psth(plot_corr_lags[t_sel], np.nanmean(sess_corrs, axis=1)[t_sel], utils.stderr(sess_corrs, axis=1)[t_sel], ax, plot_x0=False, label=e)

                                ax.set_title('{} ({}) vs {} ({})'.format(sorted_regions[reg_i], implant_side_info[sorted_regions[reg_i]]['side'],
                                                                         sorted_regions[reg_j], implant_side_info[sorted_regions[reg_j]]['side']))
                                ax.legend()
                                handles, labels = ax.get_legend_handles_labels()
                                ax.legend().remove()

                                if reg_i == n_regions-1:
                                    ax.set_xlabel('Time lag (s)')
                                if reg_j == 0:
                                    ax.set_ylabel('Pearson r')

                        fig.legend(handles, labels, loc='outside right center', title='Epoch')

            else:
                # if not plotting separate epochs, plot tasks on same axes
                for signal_type in signal_types:

                    signal_title, _ = fpah.get_signal_type_labels(signal_type)

                    fig, axs = plt.subplots(n_regions, n_regions, sharex=True, sharey=True, figsize=(ax_size*n_regions+2, ax_size*n_regions), layout='constrained')
                    fig.suptitle('{} Regional Cross-correlation for Subject {}. (- first leading, + first lagging)\n{}'.format(source_type_labels[source], subj_id, signal_title))

                    for reg_i in range(n_regions):
                        sorted_i = sorted_region_idxs[reg_i]
                        for reg_j in range(n_regions):
                            sorted_j = sorted_region_idxs[reg_j]

                            ax = axs[reg_i, reg_j]

                            if not plot_diag and reg_j == reg_i:
                                ax.set_axis_off()
                                continue

                            plot_utils.plot_dashlines(0, dir='h', ax=ax)
                            plot_utils.plot_dashlines(0, dir='v', ax=ax)

                            for task in plot_tasks:
                                if task == 'all':
                                    sess_corrs = np.hstack([np.stack([x_corrs[subj_id][t][s][signal_type][source]['All'][sorted_i, sorted_j, :] for s in x_corrs[subj_id][t].keys()], axis=1) for t in tasks if len(x_corrs[subj_id][t]) > 0])
                                else:
                                    sess_corrs = np.stack([x_corrs[subj_id][task][s][signal_type][source]['All'][sorted_i, sorted_j, :] for s in x_corrs[subj_id][task].keys()], axis=1)

                                plot_utils.plot_psth(plot_corr_lags[t_sel], np.nanmean(sess_corrs, axis=1)[t_sel], utils.stderr(sess_corrs, axis=1)[t_sel], ax, plot_x0=False, label=plot_beh_names[task])

                            ax.set_title('{} ({}) vs {} ({})'.format(sorted_regions[reg_i], implant_side_info[sorted_regions[reg_i]]['side'],
                                                                     sorted_regions[reg_j], implant_side_info[sorted_regions[reg_j]]['side']))
                            ax.legend()
                            handles, labels = ax.get_legend_handles_labels()
                            ax.legend().remove()

                            if reg_i == n_regions-1:
                                ax.set_xlabel('Time lag (s)')
                            if reg_j == 0:
                                ax.set_ylabel('Pearson r')

                    fig.legend(handles, labels, loc='outside right center', title='Task')


# plot combined subject averages
if plot_comb_subj:
    # stack all matrices together
    comb_xcorr = {t: {s: {st: {e: np.stack(comb_xcorr[t][s][st][e], axis=-1) for e in epochs} for st in plot_source_types} for s in signal_types} for t in tasks}
    comb_xcorr_weights = {t: {s: {st: {e: np.stack(comb_xcorr_weights[t][s][st][e], axis=-1) for e in epochs} for st in plot_source_types} for s in signal_types} for t in tasks}

    for source in plot_source_types:
        t_sel = t_sels[source]
        plot_corr_lags = corr_lags[source]

        for signal_type in signal_types:
            signal_title, _ = fpah.get_signal_type_labels(signal_type)

            if plot_sep_epochs:
                for task in plot_tasks:

                    fig, axs = plt.subplots(len(all_regions), len(all_regions), sharey=True,
                                            figsize=(ax_size*len(all_regions)+2, ax_size*len(all_regions)), layout='constrained')
                    fig.suptitle('{} Regional Cross-correlation for All Subjects in {}. (- first leading, + first lagging)\n{}'.format(source_type_labels[source], plot_beh_names[task], signal_title))

                    for reg_i in range(len(all_regions)):
                        for reg_j in range(len(all_regions)):

                            ax = axs[reg_i, reg_j]

                            if not plot_diag and reg_j == reg_i:
                                ax.set_axis_off()
                                continue

                            plot_utils.plot_dashlines(0, dir='h', ax=ax)
                            plot_utils.plot_dashlines(0, dir='v', ax=ax)

                            for e in plot_epochs:
                                if task == 'all':
                                    comb_corrs = np.hstack([comb_xcorr[t][signal_type][source][e][reg_i, reg_j, :, :] for t in tasks])
                                    comb_weights = np.hstack([comb_xcorr_weights[t][signal_type][source][e][reg_i, reg_j, :, :] for t in tasks])
                                else:
                                    comb_corrs = comb_xcorr[task][signal_type][source][e][reg_i, reg_j, :, :]
                                    comb_weights = comb_xcorr_weights[task][signal_type][source][e][reg_i, reg_j, :, :]

                                plot_utils.plot_psth(plot_corr_lags[t_sel], utils.weighted_mean(comb_corrs, comb_weights, axis=1)[t_sel],
                                                     utils.weighted_se(comb_corrs, comb_weights, axis=1)[t_sel], ax, plot_x0=False, label=e)

                            ax.set_title('{} vs {}'.format(all_regions[reg_i], all_regions[reg_j]))
                            ax.legend()
                            handles, labels = ax.get_legend_handles_labels()
                            ax.legend().remove()

                            ax.set_xlabel('Time lag (s)')
                            if reg_j == 0:
                                ax.set_ylabel('Pearson r')

                    fig.legend(handles, labels, loc='outside right center', title='Epoch')

            else:

                fig, axs = plt.subplots(len(all_regions), len(all_regions), sharey=True,
                                        figsize=(ax_size*len(all_regions)+2, ax_size*len(all_regions)), layout='constrained')
                fig.suptitle('{} Regional Cross-correlation for All Subjects. (- first leading, + first lagging)\n{}'.format(source_type_labels[source], signal_title))

                for reg_i in range(len(all_regions)):
                    for reg_j in range(len(all_regions)):

                        ax = axs[reg_i, reg_j]

                        if not plot_diag and reg_j == reg_i:
                            ax.set_axis_off()
                            continue

                        plot_utils.plot_dashlines(0, dir='h', ax=ax)
                        plot_utils.plot_dashlines(0, dir='v', ax=ax)

                        for task in plot_tasks:
                            if task == 'all':
                                comb_corrs = np.hstack([comb_xcorr[t][signal_type][source]['All'][reg_i, reg_j, :, :] for t in tasks])
                                comb_weights = np.hstack([comb_xcorr_weights[t][signal_type][source]['All'][reg_i, reg_j, :, :] for t in tasks])
                            else:
                                comb_corrs = comb_xcorr[task][signal_type][source]['All'][reg_i, reg_j, :, :]
                                comb_weights = comb_xcorr_weights[task][signal_type][source]['All'][reg_i, reg_j, :, :]

                            plot_utils.plot_psth(plot_corr_lags[t_sel], utils.weighted_mean(comb_corrs, comb_weights, axis=1)[t_sel],
                                                 utils.weighted_se(comb_corrs, comb_weights, axis=1)[t_sel], ax, plot_x0=False, label=plot_beh_names[task])

                        ax.set_title('{} vs {}'.format(all_regions[reg_i], all_regions[reg_j]))
                        ax.legend()
                        handles, labels = ax.get_legend_handles_labels()
                        ax.legend().remove()

                        ax.set_xlabel('Time lag (s)')
                        if reg_j == 0:
                            ax.set_ylabel('Pearson r')

                fig.legend(handles, labels, loc='outside right center', title='Task')

            # plot cross-correlations between each region and all others on the same axis
            if plot_sep_epochs:

                for task in plot_tasks:

                    fig, axs = plt.subplots(len(all_regions), len(plot_epochs), sharex=False, sharey=True,
                                            figsize=(ax_size*len(plot_epochs)+2, ax_size*len(all_regions)), layout='constrained')
                    fig.suptitle('{} Cross-correlations by Epoch for All Subject in {}. (- leading, + lagging)\n{}'.format(source_type_labels[source], plot_beh_names[task], signal_title))

                    for epoch_i, epoch in enumerate(plot_epochs):
                        for reg_i in range(len(all_regions)):
                            ax = axs[reg_i, epoch_i]
                            plot_utils.plot_dashlines(0, dir='h', ax=ax)
                            plot_utils.plot_dashlines(0, dir='v', ax=ax)
                            ax.set_title('{}, {}'.format(all_regions[reg_i], epoch))
                            ax.set_xlabel('Time lag (s)')

                            for reg_j in range(len(all_regions)):

                                if reg_i == reg_j:
                                    continue

                                if task == 'all':
                                    comb_corrs = np.hstack([comb_xcorr[t][signal_type][source][epoch][reg_i, reg_j, :, :] for t in tasks])
                                    comb_weights = np.hstack([comb_xcorr_weights[t][signal_type][source][epoch][reg_i, reg_j, :, :] for t in tasks])
                                else:
                                    comb_corrs = comb_xcorr[task][signal_type][source][epoch][reg_i, reg_j, :, :]
                                    comb_weights = comb_xcorr_weights[task][signal_type][source][epoch][reg_i, reg_j, :, :]

                                plot_utils.plot_psth(plot_corr_lags[t_sel], utils.weighted_mean(comb_corrs, comb_weights, axis=1)[t_sel],
                                                     utils.weighted_se(comb_corrs, comb_weights, axis=1)[t_sel], ax, plot_x0=False,
                                                     color=region_colors[all_regions[reg_j]])

                                if epoch_i == 0:
                                    ax.set_ylabel('Pearson r')

                    handles = []
                    labels = []
                    for reg in all_regions:
                        handles.append(mpatches.Patch(color=region_colors[reg]))
                        labels.append(reg)

                    fig.legend(handles, labels, loc='outside right center')

            else:

                fig, axs = plt.subplots(len(plot_tasks), len(all_regions), sharex=False, sharey=True,
                                        figsize=(ax_size*len(all_regions)+2, ax_size*len(plot_tasks)), layout='constrained')
                axs = axs.reshape(len(plot_tasks), len(all_regions))

                fig.suptitle('{} Cross-correlations for All Subjects. (- leading, + lagging)\n{}'.format(source_type_labels[source], signal_title))

                for task_i, task in enumerate(plot_tasks):

                    for reg_i in range(len(all_regions)):
                        ax = axs[task_i, reg_i]
                        plot_utils.plot_dashlines(0, dir='h', ax=ax)
                        plot_utils.plot_dashlines(0, dir='v', ax=ax)
                        ax.set_title('{}, {}'.format(all_regions[reg_i], plot_beh_names[task]))
                        ax.set_xlabel('Time lag (s)')

                        for reg_j in range(len(all_regions)):

                            if reg_i == reg_j:
                                continue

                            if task == 'all':
                                comb_corrs = np.hstack([comb_xcorr[t][signal_type][source]['All'][reg_i, reg_j, :, :] for t in tasks])
                                comb_weights = np.hstack([comb_xcorr_weights[t][signal_type][source]['All'][reg_i, reg_j, :, :] for t in tasks])
                            else:
                                comb_corrs = comb_xcorr[task][signal_type][source]['All'][reg_i, reg_j, :, :]
                                comb_weights = comb_xcorr_weights[task][signal_type][source]['All'][reg_i, reg_j, :, :]

                            plot_utils.plot_psth(plot_corr_lags[t_sel], utils.weighted_mean(comb_corrs, comb_weights, axis=1)[t_sel],
                                                 utils.weighted_se(comb_corrs, comb_weights, axis=1)[t_sel], ax, plot_x0=False,
                                                 color=region_colors[all_regions[reg_j]])

                            if reg_i == 0:
                                ax.set_ylabel('Pearson r')

                handles = []
                labels = []
                for reg in all_regions:
                    handles.append(mpatches.Patch(color=region_colors[reg]))
                    labels.append(reg)

                fig.legend(handles, labels, loc='outside right center')


            # plot bilateral correlations
            bilat_xcorr = {t: {e: {r: [] for r in all_regions} for e in epochs} for t in tasks}
            bilat_corr_diff = {t: {e: {r: [] for r in all_regions} for e in epochs} for t in tasks}

            for subj_id in subj_ids:
                subj_regions = x_corr_regions[subj_id]
                reg_mapping = get_subj_region_mapping(subj_regions)
                subj_bilat_regions = [r for r in all_regions if sum([reg_mapping[sr] == r for sr in subj_regions]) > 1]

                for task in tasks:
                    if len(x_corrs[subj_id][task]) == 0:
                        continue

                    for e in epochs:
                        for region in subj_bilat_regions:
                            reg_idxs = [i for i,r in enumerate(subj_regions) if reg_mapping[r] == region]
                            subj_xcorrs = []
                            subj_corr_diffs = []

                            for reg_i in range(len(reg_idxs)-1):
                                for reg_j in np.arange(reg_i+1, len(reg_idxs)):
                                    idx_i = reg_idxs[reg_i]
                                    idx_j = reg_idxs[reg_j]

                                    for s in x_corrs[subj_id][task].keys():
                                        sess_xcorr = np.nanmean(np.stack([x_corrs[subj_id][task][s][signal_type][source][e][idx_i, idx_j, :],
                                                                          x_corrs[subj_id][task][s][signal_type][source][e][idx_j, idx_i, :]], axis=1), axis=1)
                                        sess_autocorr = np.nanmean(np.stack([x_corrs[subj_id][task][s][signal_type][source][e][idx_i, idx_i, :],
                                                                             x_corrs[subj_id][task][s][signal_type][source][e][idx_j, idx_j, :]], axis=1), axis=1)
                                        sess_corr_diff = sess_autocorr - sess_xcorr

                                        subj_xcorrs.append(sess_xcorr)
                                        subj_corr_diffs.append(sess_corr_diff)

                            if len(subj_xcorrs) > 0:
                                bilat_xcorr[task][e][region].append(np.nanmean(np.stack(subj_xcorrs, axis=1), axis=1))
                                bilat_corr_diff[task][e][region].append(np.nanmean(np.stack(subj_corr_diffs, axis=1), axis=1))

            plot_bilat_regions = [r for r in all_regions if any([len(bilat_xcorr[t][e][r]) > 0 for t in tasks for e in epochs])]

            if len(plot_bilat_regions) > 0:
                if plot_sep_epochs:

                    for i in range(2):

                        if i == 0:
                            plot_data = bilat_xcorr
                            data_title = 'Cross-correlations'
                            data_ylabel = 'Pearson r'
                        else:
                            plot_data = bilat_corr_diff
                            data_title = 'Correlation Diffs'
                            data_ylabel = 'Pearson r Diff (auto - cross)'

                        # group by region

                        fig, axs = plt.subplots(len(plot_tasks), len(plot_bilat_regions), sharex=True, sharey=True,
                                                figsize=(ax_size*len(plot_bilat_regions)+2, ax_size*len(plot_tasks)), layout='constrained')
                        axs = np.reshape(axs, (len(plot_tasks), len(plot_bilat_regions)))
                        fig.suptitle('{} Bilateral {} by Epoch for All Subjects. (- leading, + lagging)\n{}'.format(source_type_labels[source], data_title, signal_title))

                        for task_i, task in enumerate(plot_tasks):
                            for reg_i, region in enumerate(plot_bilat_regions):
                                ax = axs[task_i, reg_i]
                                plot_utils.plot_dashlines(0, dir='h', ax=ax)
                                plot_utils.plot_dashlines(0, dir='v', ax=ax)
                                ax.set_title('{}, {}'.format(region, plot_beh_names[task]))
                                ax.set_xlabel('Time lag (s)')

                                for epoch in plot_epochs:
                                    if task == 'all':
                                        bilat_corrs = [corr for t in tasks for corr in plot_data[t][epoch][region]]
                                    else:
                                        bilat_corrs = plot_data[task][epoch][region]

                                    if len(bilat_corrs) == 0:
                                        continue

                                    bilat_corrs = np.stack(bilat_corrs, axis=1)
                                    plot_utils.plot_psth(plot_corr_lags[t_sel], np.nanmean(bilat_corrs, axis=1)[t_sel],
                                                         utils.stderr(bilat_corrs, axis=1)[t_sel], ax, plot_x0=False,
                                                         label=epoch)

                                if reg_i == 0:
                                    ax.set_ylabel(data_ylabel)

                                ax.legend()
                                handles, labels = ax.get_legend_handles_labels()
                                ax.legend().remove()

                        fig.legend(handles, labels, loc='outside right center')

                        # group by epoch

                        fig, axs = plt.subplots(len(plot_tasks), len(plot_epochs), sharex=True, sharey=True,
                                                figsize=(ax_size*len(plot_epochs)+2, ax_size*len(plot_tasks)), layout='constrained')
                        axs = np.reshape(axs, (len(plot_tasks), len(plot_epochs)))
                        fig.suptitle('{} Bilateral {} by Epoch for All Subjects. (- leading, + lagging)\n{}'.format(source_type_labels[source], data_title, signal_title))

                        for task_i, task in enumerate(plot_tasks):
                            for epoch_i, epoch in enumerate(plot_epochs):
                                ax = axs[task_i, epoch_i]
                                plot_utils.plot_dashlines(0, dir='h', ax=ax)
                                plot_utils.plot_dashlines(0, dir='v', ax=ax)
                                ax.set_title('{}, {}'.format(plot_beh_names[task], epoch))
                                ax.set_xlabel('Time lag (s)')

                                for region in plot_bilat_regions:
                                    if task == 'all':
                                        bilat_corrs = [corr for t in tasks for corr in plot_data[t][epoch][region]]
                                    else:
                                        bilat_corrs = plot_data[task][epoch][region]

                                    if len(bilat_corrs) == 0:
                                        continue

                                    bilat_corrs = np.stack(bilat_corrs, axis=1)
                                    plot_utils.plot_psth(plot_corr_lags[t_sel], np.nanmean(bilat_corrs, axis=1)[t_sel],
                                                         utils.stderr(bilat_corrs, axis=1)[t_sel], ax, plot_x0=False,
                                                         label=region, color=region_colors[region])

                                if reg_i == 0:
                                    ax.set_ylabel(data_ylabel)

                                ax.legend()
                                handles, labels = ax.get_legend_handles_labels()
                                ax.legend().remove()

                        fig.legend(handles, labels, loc='outside right center')

                else:

                    fig, axs = plt.subplots(2, len(plot_tasks), sharex=True, sharey=True,
                                            figsize=(ax_size*len(plot_tasks)+2, 2*ax_size), layout='constrained')
                    axs = np.reshape(axs, (2, len(plot_tasks)))
                    fig.suptitle('{} Bilateral Cross-correlations for All Subjects. (- leading, + lagging)\n{}'.format(source_type_labels[source], signal_title))

                    for task_i, task in enumerate(plot_tasks):
                        xcorr_ax = axs[0,task_i]
                        diff_ax = axs[1,task_i]

                        plot_utils.plot_dashlines(0, dir='h', ax=xcorr_ax)
                        plot_utils.plot_dashlines(0, dir='v', ax=xcorr_ax)

                        plot_utils.plot_dashlines(0, dir='h', ax=diff_ax)
                        plot_utils.plot_dashlines(0, dir='v', ax=diff_ax)

                        xcorr_ax.set_title('Cross-correlations, {}'.format(plot_beh_names[task]))
                        xcorr_ax.set_xlabel('Time lag (s)')

                        diff_ax.set_title('Correlation Diffs, {}'.format(plot_beh_names[task]))
                        diff_ax.set_xlabel('Time lag (s)')

                        if task_i == 0:
                            xcorr_ax.set_ylabel('Pearson r')
                            diff_ax.set_ylabel('Pearson r Diff (auto - cross)')

                        for region in plot_bilat_regions:

                            if task == 'all':
                                bilat_xcorrs = [corr for t in tasks for corr in bilat_xcorr[t]['All'][region]]
                                bilat_corr_diffs = [corr for t in tasks for corr in bilat_corr_diff[t]['All'][region]]
                            else:
                                bilat_xcorrs = bilat_xcorr[task]['All'][region]
                                bilat_corr_diffs = bilat_corr_diff[task]['All'][region]

                            if len(bilat_xcorrs) == 0:
                                continue

                            bilat_xcorrs = np.stack(bilat_xcorrs, axis=1)
                            bilat_corr_diffs = np.stack(bilat_corr_diffs, axis=1)

                            plot_utils.plot_psth(plot_corr_lags[t_sel], np.nanmean(bilat_xcorrs, axis=1)[t_sel],
                                                 utils.stderr(bilat_corrs, axis=1)[t_sel], xcorr_ax, plot_x0=False,
                                                 color=region_colors[region])

                            plot_utils.plot_psth(plot_corr_lags[t_sel], np.nanmean(bilat_corr_diffs, axis=1)[t_sel],
                                                 utils.stderr(bilat_corrs, axis=1)[t_sel], diff_ax, plot_x0=False,
                                                 color=region_colors[region])

                    handles = []
                    labels = []
                    for reg in plot_bilat_regions:
                        handles.append(mpatches.Patch(color=region_colors[reg]))
                        labels.append(reg)

                    fig.legend(handles, labels, loc='outside right center')

