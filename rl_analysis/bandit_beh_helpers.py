# -*- coding: utf-8 -*-
"""
Created on Wed Mar  5 12:03:59 2025

@author: tanne
"""

# %% Imports

import init
import pandas as pd
from pyutils import utils
from sys_neuro_tools import plot_utils
import hankslab_db.basicRLtasks_db as db
from hankslab_db import db_access
import beh_analysis_helpers as bah
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import seaborn as sb
import copy
import sklearn.linear_model as lm
from sklearn.metrics import r2_score
import statsmodels.api as sm
import re

# %% Trial History Labels

def make_trial_hist_labels(sess_data, n_back=3):
    ''' Make labels to represent the prior choice/outcome history.
        Labels go left to right for successive trials back (i.e. t-1, t-2, t-3, ...) and have a capital letter for rewarded and lowercase for unrewarded
        The first label is always 'A' or 'a' representing that we are comparing all choices further back in time to the immediately previous choice (t-1)
        and the subsequent labels are A/a for choices to the same side as t-1 choice or B/b for choices to the different side as the t-1 choice
    '''

    if not bah.trial_hist_exists(sess_data):
        bah.calc_trial_hist(sess_data, n_back=n_back)

    sess_data['trial_hist_label ({})'.format(n_back)] = sess_data.apply(lambda x: _get_trial_hist_label(x['choice_hist'], x['rew_hist'], n_back), axis=1)


def _get_trial_hist_label(choice_hist, rew_hist, n_back):
    label = []
    same_choice_hist = choice_hist == choice_hist[0]

    for i in range(n_back):
        if np.isnan(rew_hist[i]):
            label.append('_')
        else:
            if same_choice_hist[i]:
                if rew_hist[i] == 1:
                    label.append('A')
                else:
                    label.append('a')
            else:
                if rew_hist[i] == 1:
                    label.append('B')
                else:
                    label.append('b')

    return ''.join(label)

def get_unique_hist_labels(sess_data, col, n_back):

    #hist_labels = sorted(np.unique(sess_data['{} ({})'.format(col, n_back)]), key=lambda s: (s.lower(), s))
    hist_labels = np.unique(sess_data['{} ({})'.format(col, n_back)])
    # remove history labels with missing history elements denoted by '_'
    hist_labels = hist_labels[np.char.find(hist_labels.astype(str), '_') == -1]

    return hist_labels

def make_rew_hist_labels(sess_data, n_back=3):
    ''' Make labels to represent the prior outcome history.
        Labels go left to right for successive trials back (i.e. t-1, t-2, t-3, ...) and have 'R' for rewarded and 'U' for unrewarded
    '''

    if not bah.trial_hist_exists(sess_data):
        bah.calc_trial_hist(sess_data, n_back=n_back)

    sess_data['rew_hist_label ({})'.format(n_back)] = sess_data['rew_hist'].apply(lambda x: _get_rew_hist_label(x, n_back))


def _get_rew_hist_label(rew_hist, n_back):
    label = []

    for i in range(n_back):
        if np.isnan(rew_hist[i]):
            label.append('_')
        else:
            if rew_hist[i] == 1:
                label.append('R')
            else:
                label.append('U')

    return ''.join(label)

# %% Session Groups

def get_block_history_session_groups(sess_data):
    block_history_cols = ['block_prob', 'block_prob_prev_sess', 'num_prev_block_prob_sess']
    session_groups = []
    for block_history in sess_data.groupby(block_history_cols, observed=True).indices:
        br, prev_br, n_prev = block_history
        session_label = 'session' if n_prev == 1 else 'sessions'

        unique_block_title = '{} Block\nAfter {} {} at {}'.format(br, n_prev, session_label, prev_br)
        if br == prev_br:
            group_block_title = 'After {} same {}'.format(n_prev, session_label)
        else:
            group_block_title = 'After {} diff {}'.format(n_prev, session_label)

        session_groups.append({'unique_title': unique_block_title, 'group_title': group_block_title,
                               'group_sel': dict(zip(block_history_cols, block_history))})
    return session_groups


def filter_session_groups(sess_data, session_groups=None):
    ''' Return group metadata and full trial tables keyed by unique_title.

        Pass session groups as dictionaries with unique_title and group_sel keys.
        Each result keeps the original fields and puts its trial table under data.
        A session is included if at least one trial matches all criteria for the group.
        Lists of values match any listed value, and None matches missing values.
    '''
    if session_groups is None:
        block_rates = sorted(sess_data['block_prob'].dropna().unique())
        session_groups = [{'unique_title': rate, 'group_sel': {'block_prob': rate}} for rate in block_rates]

    session_index = pd.MultiIndex.from_frame(sess_data[['subjid', 'sessid']])
    grouped_data = {}

    for session_group in session_groups:
        label = session_group['unique_title']
        if label in grouped_data:
            raise ValueError('Duplicate session group name {!r}'.format(label))
        trial_sel = np.ones(len(sess_data), dtype=bool)
        for col, values in session_group['group_sel'].items():
            if col not in sess_data:
                raise KeyError('Session group {!r} uses unknown column {!r}'.format(label, col))
            trial_sel &= _match_session_group_values(sess_data[col], values).to_numpy()

        matching_sessions = session_index[trial_sel]
        grouped_data[label] = dict(session_group, data=sess_data.loc[session_index.isin(matching_sessions)])

    return grouped_data


def _match_session_group_values(col_data, values):
    if not pd.api.types.is_list_like(values):
        values = [values]
    values = pd.Series(list(values), dtype=object)
    col_sel = col_data.isin(values.dropna())
    if values.isna().any():
        col_sel |= col_data.isna()
    return col_sel


def _session_group_shapes(titles):
    comp_shapes = ['o', 's', 'D', '^', 'v', '<', '>', 'p', 'h', 'P', 'X', '*']
    return {title: comp_shapes[i] if i < len(comp_shapes) else '${}$'.format(i+1)
            for i, title in enumerate(dict.fromkeys(titles))}


def _session_group_x_positions(group_data, x_col, valid_col, x_pos):
    group_x_pos = {}
    tick_groups = {tick: [] for tick in x_pos}
    for label, data in group_data.items():
        for tick in data.loc[data[valid_col].notna(), x_col].dropna().unique():
            if tick in tick_groups:
                tick_groups[tick].append(label)
    for tick, labels in tick_groups.items():
        for i, label in enumerate(labels):
            offset = 0.6 * (i - (len(labels)-1)/2) / len(labels)
            group_x_pos.setdefault(label, {})[tick] = x_pos[tick] + offset
    return group_x_pos



# %% Trial Counts

def plot_session_trial_counts(sess_data, subj_groups=None, session_groups=None, group_by_genotype=True):
    split_subjects = subj_groups is not None
    if split_subjects:
        sess_data = sess_data[sess_data['subjid'].isin(utils.flatten(subj_groups))]
    else:
        subj_groups = {'All Subjects': None}
    grouped_sessions = filter_session_groups(sess_data, session_groups)
    if not grouped_sessions:
        return

    session_keys = ['subjid', 'sessid']
    session_trial_counts = {label: group['data'].groupby(session_keys, observed=True).size().reset_index(name='n_trials')
                            for label, group in grouped_sessions.items()}
    all_counts = pd.concat(session_trial_counts.values()).drop_duplicates(session_keys)['n_trials']
    if all_counts.empty:
        return

    bins = np.histogram_bin_edges(all_counts, bins='auto')
    session_titles = {label: '{} Block'.format(label) if session_groups is None else label
                      for label in session_trial_counts}
    if group_by_genotype:
        panel_labels, series_labels = session_trial_counts, subj_groups
        n_cols = min(3, len(panel_labels))
    else:
        panel_labels, series_labels = subj_groups, session_trial_counts
        n_cols = len(panel_labels)
    n_rows = int(np.ceil(len(panel_labels) / n_cols))
    fig_height = 3*n_rows
    if not group_by_genotype:
        legend_lines = sum(str(title).count('\n') + 1 for title in session_titles.values())
        fig_height = max(fig_height, 1+0.25*legend_lines)
    series_colors = ['C{}'.format(i) for i in range(len(series_labels))]
    if not group_by_genotype and len(series_labels) > len(plt.rcParams['axes.prop_cycle']):
        series_colors = sb.color_palette('husl', len(series_labels))
    figsize = (4*n_cols, fig_height)
    fig, axs = plt.subplots(n_rows, n_cols, layout='constrained', figsize=figsize,
                            sharex=True, sharey=True, squeeze=False)
    fig.suptitle('Session Trial Counts by Genotype' if split_subjects else 'Session Trial Counts')

    series_titles = list(series_labels) if group_by_genotype else list(session_titles.values())
    legend_handles = {}
    for ax, panel in zip(axs.flat, panel_labels):
        for series, series_title, color in zip(series_labels, series_titles, series_colors):
            label, group = (panel, series) if group_by_genotype else (series, panel)
            counts = session_trial_counts[label]
            trial_counts = counts['n_trials']
            if split_subjects:
                trial_counts = trial_counts[counts['subjid'].isin(subj_groups[group])]
            if len(trial_counts) == 0:
                continue
            _, _, patches = ax.hist(trial_counts, bins=bins, weights=np.full(len(trial_counts), 1/len(trial_counts)),
                                    histtype='step', color=color, label=series_title)
            legend_handles.setdefault(series, patches[0])
        panel_title = session_titles[panel] if group_by_genotype else panel
        ax.set_title(panel_title)
        ax.set_xlabel('Trials per Session')
        ax.set_ylabel('Proportion of Sessions')
        ax.tick_params(labelbottom=True)

    for ax in list(axs.flat)[len(panel_labels):]:
        ax.set_axis_off()
    if split_subjects or not group_by_genotype:
        axs[0,-1].legend(handles=[legend_handles[series] for series in series_labels if series in legend_handles],
                         loc='center left', bbox_to_anchor=(1, 0.5))

    counts_by_block = {}
    group_titles = {}
    for label, session_group in grouped_sessions.items():
        block_sessions = session_group['data'][session_keys + ['block_prob']].dropna(subset=['block_prob']).drop_duplicates()
        criteria = session_group['group_sel']
        if 'block_prob' in criteria:
            block_sessions = block_sessions[_match_session_group_values(block_sessions['block_prob'], criteria['block_prob'])]
        # Use the block rate to place the full-session count on the x-axis.
        counts_by_block[label] = block_sessions.merge(session_trial_counts[label], on=session_keys)
        group_titles[label] = session_group.get('group_title') or label

    block_rates = sorted({rate for counts in counts_by_block.values() for rate in counts['block_prob'].unique()})
    if not block_rates:
        return
    x_pos = {rate: i for i, rate in enumerate(block_rates)}
    group_x_pos = _session_group_x_positions(counts_by_block, 'block_prob', 'n_trials', x_pos)
    group_shapes = _session_group_shapes(group_titles.values()) if session_groups is not None else {}

    mean_handles = []
    if split_subjects:
        mean_handles.append(Line2D([], [], linestyle='none', label='Genotype'))
        mean_handles.extend(Line2D([], [], color='C{}'.format(i), marker='o', linestyle='none', alpha=0.6, label=group)
                            for i, group in enumerate(subj_groups))
    if group_shapes:
        mean_handles.append(Line2D([], [], linestyle='none', label='Session Group'))
        mean_handles.extend(Line2D([], [], color='0.25', marker=marker, linestyle='none', label=title)
                            for title, marker in group_shapes.items())

    mean_fig, mean_ax = plt.subplots(layout='constrained', figsize=(max(6, 1.1*len(block_rates)), max(3, 0.8+0.28*len(mean_handles))))
    mean_fig.suptitle('Mean Session Trial Counts by Genotype' if split_subjects else 'Mean Session Trial Counts')
    for i, group_subjs in enumerate(subj_groups.values()):
        for label, counts in counts_by_block.items():
            if split_subjects:
                counts = counts[counts['subjid'].isin(group_subjs)]
            marker = group_shapes.get(group_titles[label], 'o')
            for rate, trial_counts in counts.groupby('block_prob', observed=True)['n_trials']:
                sem = trial_counts.sem() if len(trial_counts) > 1 else None
                mean_ax.errorbar(group_x_pos[label][rate], trial_counts.mean(), yerr=sem,
                                 marker=marker, linestyle='none', capsize=4, color='C{}'.format(i), alpha=0.6)
    mean_ax.set_xticks(np.arange(len(block_rates)), block_rates)
    mean_ax.set_xlim(-0.5, len(block_rates)-0.5)
    mean_ax.set_xlabel('Block Reward Probability (High/Low %)')
    mean_ax.set_ylabel('Mean Trials per Session (± SEM)')
    if mean_handles:
        legend = mean_ax.legend(handles=mean_handles, loc='center left', bbox_to_anchor=(1, 0.5))
        for entry in legend.get_texts():
            if entry.get_text() in ['Genotype', 'Session Group']:
                entry.set_fontweight('bold')


def analyze_trial_hist_counts(sess_data, n_back=3, plot_suffix=''):

    if not bah.trial_hist_exists(sess_data):
        bah.calc_trial_hist(sess_data, n_back)

    hist_label_col = 'trial_hist_label ({})'.format(n_back)

    if not hist_label_col in sess_data.columns:
        make_trial_hist_labels(sess_data, n_back)

    # get trial history frequency
    trial_hist_counts = bah.get_count_dict(sess_data, 'subjid', hist_label_col, normalize=False)[hist_label_col]
    # remove trial hist labels for trials less than n_back
    unique_hist_labels = get_unique_hist_labels(sess_data, 'trial_hist_label', n_back)
    trial_hist_counts = trial_hist_counts[unique_hist_labels]
    # convert counts to percentages
    trial_hist_pct = trial_hist_counts.div(trial_hist_counts.sum(axis=1), axis=0)*100

    trial_hist_pct_plot = trial_hist_pct.reset_index().melt(id_vars='subjid', var_name=hist_label_col, value_name='pct')

    # get frequency of each choice/outcome at each trial back latency and at the current trial
    current_trial_mets = []
    t_back_hist = []

    for subj in np.unique(sess_data['subjid']):
        subj_data = sess_data[sess_data['subjid'] == subj]
        choice_hist_mat = np.vstack(subj_data['choice_hist'])
        rew_hist_mat = np.vstack(subj_data['rew_hist'])
        choices = subj_data['choice'].to_numpy()
        rewarded = subj_data['rewarded'].to_numpy()

        for choice in ['Left', 'Right']:
            if choice == 'Left':
                choice_sel = choices == 'left'
            else:
                choice_sel = choices == 'right'

            for rew in ['Rewarded', 'Unrewarded']:
                if rew == 'Rewarded':
                    rew_sel = rewarded
                else:
                    rew_sel = ~rewarded

                current_trial_mets.append({'subj': subj, 't_back': 0, 'Trial Type': '{}/{}'.format(choice, rew),
                                           'pct': np.sum(choice_sel & rew_sel)/len(choices)})

        for i in range(n_back):
            valid_sel = ~np.isnan(rew_hist_mat[:,i])

            for choice in ['Same', 'Diff']:
                if choice == 'Same':
                    choice_sel = choice_hist_mat[:,i] == choices
                else:
                    choice_sel = choice_hist_mat[:,i] != choices

                for rew in ['Rewarded', 'Unrewarded']:
                    if rew == 'Rewarded':
                        rew_sel = rew_hist_mat[:,i] == 1
                    else:
                        rew_sel = rew_hist_mat[:,i] == 0

                    t_back_hist.append({'subj': subj, 't_back': i+1, 'Trial Type': '{}/{}'.format(choice, rew),
                                        'pct': np.sum(valid_sel & choice_sel & rew_sel)/np.sum(valid_sel)})

    current_trial_mets = pd.DataFrame(current_trial_mets)
    t_back_hist = pd.DataFrame(t_back_hist)

    fig = plt.figure(layout='constrained', figsize=(12, 6))
    fig.suptitle('Trial History Frequencies{}'.format(plot_suffix))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1,3])

    # plot frequency of current choice/outcome
    ax = fig.add_subplot(gs[0, 0])
    sb.barplot(current_trial_mets, x='t_back', y='pct', errorbar='se', hue='Trial Type', palette='colorblind', ax=ax)
    sb.stripplot(current_trial_mets, x='t_back', y='pct', hue='Trial Type', color='black', alpha=0.5, legend=False, dodge=True)
    ax.set_title('Trial Choice/Outcome Frequency')
    ax.set_xlabel('Trial Back')
    ax.set_ylabel('% Occurance')

    # plot frequency of choice/outcome history at each trial back latency based on current choice
    ax = fig.add_subplot(gs[0, 1])
    sb.barplot(t_back_hist, x='t_back', y='pct', errorbar='se', hue='Trial Type', palette='colorblind', ax=ax)
    sb.stripplot(t_back_hist, x='t_back', y='pct', hue='Trial Type', color='black', alpha=0.5, legend=False, dodge=True)
    ax.set_title('Relative Choice/Outcome Frequency at Each Trial Back')
    ax.set_xlabel('Trial Back')
    ax.set_ylabel('% Occurance')

    # Plot the frequency of trial histories irrespective of current choice
    ax = fig.add_subplot(gs[1, :])
    sb.barplot(trial_hist_pct_plot, x=hist_label_col, y='pct', order=unique_hist_labels, errorbar='se', color='black', alpha=0.5, ax=ax)
    sb.stripplot(trial_hist_pct_plot, x=hist_label_col, y='pct', order=unique_hist_labels, hue='subjid', ax=ax, palette='colorblind', alpha=0.7)
    ax.set_title('Choice/Outcome History Relative to Previous Trial Choice')
    ax.set_xlabel('Trial History Label (t-1 -> t-{})'.format(n_back))
    ax.set_ylabel('% Occurance')
    ax.legend(loc='best', ncol=2)


def count_block_lengths(sess_data, meta_subj=True, ind_subj=True, block_bin_width=2, epoch_bin_width=1,
                        plot_all_block=False, plot_ind_block=True, plot_suffix='', subj_groups=None):

    subj_ids = []
    if ind_subj:
        subj_ids.extend(np.unique(sess_data['subjid']).tolist())
    if meta_subj:
        subj_ids.append('all')

    for subj in subj_ids:
        # For the meta-subject, optionally split into groups
        if subj == 'all' and subj_groups is not None:
            plot_datasets = {group: sess_data[sess_data['subjid'].isin(group_subjs)]
                             for group, group_subjs in subj_groups.items()}
        else:
            if subj == 'all':
                subj_sess = sess_data
            else:
                subj_sess = sess_data[sess_data['subjid'] == subj]
            plot_datasets = {subj: subj_sess}

        # Calculate block lengths for each dataset
        results = {}

        for group, subj_sess in plot_datasets.items():

            subj_sess_ids = np.unique(subj_sess['sessid'])
            subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']

            block_rates = np.unique(subj_sess_resp['block_prob'])
            block_lengths = {br: [] for br in block_rates}
            block_lengths['all'] = []
            consec_blocks = {br: [] for br in block_rates}

            for sess_id in subj_sess_ids:
                ind_sess = subj_sess_resp[subj_sess_resp['sessid'] == sess_id]

                if len(ind_sess) == 0:
                    continue

                # find last block trial number before switch
                # ignore the last block since it likely ended prematurely
                block_switch_trial_idx = np.nonzero(ind_sess['block_trial'] == 1)[0][1:]-1

                block_rate = ind_sess['block_prob'].to_numpy()
                prev_block_rate = block_rate[0]
                consec_block = 0

                for i in block_switch_trial_idx:
                    length = ind_sess.iloc[i]['block_trial']
                    block_lengths[block_rate[i]].append(length)
                    block_lengths['all'].append(length)

                    if block_rate[i] == prev_block_rate:
                        consec_block += 1
                    else:
                        consec_blocks[prev_block_rate].append(consec_block)
                        consec_block = 1
                        prev_block_rate = block_rate[i]

                # count the last epoch's trials
                consec_blocks[prev_block_rate].append(consec_block)

            results[group] = (block_rates, block_lengths, consec_blocks)

        # plot results
        fig, axs = plt.subplots(1,2,layout='constrained', figsize=(8,3))

        ax = axs[0]

        # Use common bins across groups
        all_block_lengths = np.concatenate([
            results[label][1]['all']
            for label in results
            if len(results[label][1]['all']) > 0
        ])

        min_len = np.min(all_block_lengths)
        max_len = np.max(all_block_lengths)
        bins = np.arange(min_len, max_len + block_bin_width, block_bin_width)
        hist_args = dict(histtype='bar', density=True, cumulative=False, bins=bins, alpha=0.5)

        for group, (block_rates, block_lengths, _) in results.items():
            if plot_all_block:
                ax.hist(block_lengths['all'], **hist_args, label='All, {}'.format(group))
            if plot_ind_block:
                for br in block_rates:
                    ax.hist(block_lengths[br], **hist_args, label='{}, {}'.format(br, group))

        ax.set_title('Block Trial Lengths ({}){}'.format(subj, plot_suffix))
        ax.set_xlabel('Block Length (trials)')
        ax.set_ylabel('Proportion')
        ax.legend()

        ax = axs[1]

        all_epoch_lengths = np.concatenate([
            np.concatenate([
                consec_blocks[br]
                for br in block_rates
                if len(consec_blocks[br]) > 0
            ])
            for block_rates, _, consec_blocks in results.values()
        ])

        min_len = np.min(all_epoch_lengths)
        max_len = np.max(all_epoch_lengths)
        bins = np.arange(min_len, max_len + epoch_bin_width, epoch_bin_width)
        hist_args = dict(histtype='bar', density=True, cumulative=False, bins=bins, alpha=0.5)

        for group, (block_rates, _, consec_blocks) in results.items():
            for br in block_rates:
                ax.hist(consec_blocks[br], **hist_args, label='{}, {}'.format(br, group))

        ax.set_title('Block Epoch Lengths ({}){}'.format(subj, plot_suffix))
        ax.set_xlabel('Epoch Length (blocks)')
        ax.set_ylabel('Proportion')
        ax.legend()

# %% Choice Probability Methods


def analyze_choice_behavior(sess_data, n_back_hist=3, plot_simple_summary=False, meta_subj=True, ind_subj=True,
                            plot_suffix='', subj_groups=None, session_groups=None):

    subj_ids = []
    if ind_subj:
        subj_ids.extend(np.unique(sess_data['subjid']).tolist())
    if meta_subj:
        subj_ids.append('all')

    figs = {s: [] for s in subj_ids}

    if not bah.trial_hist_exists(sess_data):
        bah.calc_trial_hist(sess_data, n_back_hist)

    make_trial_hist_labels(sess_data, n_back_hist)
    make_rew_hist_labels(sess_data, n_back_hist)
    # have just 2 trials back as well
    make_rew_hist_labels(sess_data, 2)

    block_rates = np.sort(sess_data['block_prob'].unique())
    choice_block_probs = np.sort(sess_data['choice_block_prob'].unique())

    # remove no choices
    choice_block_probs = [cbp for cbp in choice_block_probs if not 'nan' in cbp]

    trial_hist_col = 'trial_hist_label ({})'.format(n_back_hist)
    trial_hist_2back_col = 'trial_hist_label (2)'
    trial_hist_labels = get_unique_hist_labels(sess_data, 'trial_hist_label', n_back_hist)
    reward_histories = [(n_back, 'rew_hist_label ({})'.format(n_back), get_unique_hist_labels(sess_data, 'rew_hist_label', n_back))
                        for n_back in (2, n_back_hist)]

    group_source = sess_data.reset_index(drop=True)
    if n_back_hist >= 2:
        group_source[trial_hist_2back_col] = group_source[trial_hist_col].str[:2]
    else:
        make_trial_hist_labels(group_source, 2)
    trial_hist_labels_2back = get_unique_hist_labels(group_source, 'trial_hist_label', 2)
    response_trials = group_source[group_source['choice'] != 'none']
    response_groups = None
    response_group_titles = {}
    group_shapes = {}
    response_x_cols = ['block_prob', 'side_prob']
    response_x_titles = ['Block Reward Probability (High/Low %)', 'Block Reward Probability (Left/Right %)']
    if session_groups is not None:
        grouped_sessions = filter_session_groups(group_source, session_groups)
        plot_block_groups = any('block_prob' in group['group_sel'] and group.get('group_title')
                                for group in grouped_sessions.values())
        response_groups = {}
        for label, session_group in grouped_sessions.items():
            group_data = session_group['data']

            # only get the relevant block rate if there are multiple in a session
            criteria = session_group['group_sel']
            if 'block_prob' in criteria:
                group_data = group_data[_match_session_group_values(group_data['block_prob'], criteria['block_prob'])]

            response_groups[label] = group_data[group_data['choice'] != 'none']
            response_group_titles[label] = session_group.get('group_title') or label

        if plot_block_groups:
            group_shapes = _session_group_shapes(response_group_titles.values())
            response_x_labels = [sorted({rate for data in response_groups.values() for rate in data[col].dropna().unique()})
                                 for col in response_x_cols]
        else:
            response_x_cols = ['session_group'] * 2
            response_x_titles = ['Session Group'] * 2
            response_x_labels = [list(response_groups)] * 2
    else:
        response_x_labels = [sorted(response_trials[col].dropna().unique()) for col in response_x_cols]

    response_cols = ['chose_high', 'chose_left']
    response_x_pos = [{label: i for i, label in enumerate(labels)} for labels in response_x_labels]
    response_group_x_pos = [{} for _ in response_x_cols]
    if group_shapes:
        response_group_x_pos = [_session_group_x_positions(response_groups, x_col, rate_col, x_pos)
                                for x_col, rate_col, x_pos in zip(response_x_cols, response_cols, response_x_pos)]

    # Pair choices within the full session before selecting the starting trial's block rate.
    responses_by_session = response_trials.groupby(['subjid', 'sessid'])
    next_choice = responses_by_session['choice'].shift(-1)
    switch_trials = response_trials.loc[next_choice.notna(), ['subjid', 'rewarded', 'block_prob', 'choice_block_prob', 'chose_high']].copy()
    switch_trials['switched'] = response_trials['choice'].ne(next_choice).loc[switch_trials.index]
    trial_hist_cols = list(dict.fromkeys([trial_hist_col, trial_hist_2back_col]))
    switch_trials[trial_hist_cols] = responses_by_session[trial_hist_cols].shift(-1).loc[switch_trials.index]
    next_choice_hist = responses_by_session['choice_hist'].shift(-1).loc[switch_trials.index]
    for n_back, hist_col, labels in reward_histories:
        next_reward_hist = responses_by_session[hist_col].shift(-1).loc[switch_trials.index]
        same_side = next_choice_hist.apply(lambda choices: np.all(choices[:n_back] == choices[0]))
        switch_trials[hist_col] = next_reward_hist.where(same_side & next_reward_hist.isin(labels))
    if response_groups is None:
        switch_groups = {rate: switch_trials[switch_trials['block_prob'] == rate] for rate in block_rates}
        switch_group_titles = {rate: rate for rate in block_rates}
    else:
        switch_groups = {label: switch_trials[switch_trials.index.isin(data.index)] for label, data in response_groups.items()}
        switch_group_titles = response_group_titles

    switch_group_shapes = _session_group_shapes(switch_group_titles.values())
    switch_x_cols = ['choice_block_prob', 'block_prob']
    switch_x_labels = [sorted({rate for data in switch_groups.values() for rate in data[col].dropna().unique() if rate in rates})
                       for col, rates in zip(switch_x_cols, [set(choice_block_probs), set(block_rates)])]
    switch_x_pos = [{label: i for i, label in enumerate(labels)} for labels in switch_x_labels]
    switch_group_x_pos = [_session_group_x_positions(switch_groups, col, 'rewarded', x_pos)
                          for col, x_pos in zip(switch_x_cols, switch_x_pos)]
    history_shapes = _session_group_shapes(switch_groups)
    reward_history_rows = [('{} Trials Back'.format(n_back), 'Reward History (t-1 to t-{})'.format(n_back), hist_col, labels)
                           for n_back, hist_col, labels in reward_histories]
    choice_history_rows = [('Previously Rewarded (A)' if prefix == 'A' else 'Previously Unrewarded (a)',
                            'Choice/Outcome History (t-1 to t-{})'.format(n_back_hist), trial_hist_col,
                            [label for label in trial_hist_labels if label.startswith(prefix)])
                           for prefix in ('A', 'a')]
    choice_history_rows.insert(0, ('2 Trials Back', 'Choice/Outcome History (t-1 to t-2)',
                                   trial_hist_2back_col, trial_hist_labels_2back))
    history_figures = [('Switch Probabilities by Same-Side Reward History', reward_history_rows),
                       ('Switch Probabilities by Trial History', choice_history_rows)]
    history_x_positions = [[_session_group_x_positions(switch_groups, hist_col, 'switched',
                                                        {label: i for i, label in enumerate(labels)})
                            for _, _, hist_col, labels in rows] for _, rows in history_figures]

    for subj in subj_ids:
        # For the meta-subject, optionally split into groups
        if subj == 'all' and subj_groups is not None:
            plot_datasets = {group: sess_data[sess_data['subjid'].isin(group_subjs)]
                             for group, group_subjs in subj_groups.items()}
            n_groups = len(subj_groups.items())
        else:
            if subj == 'all':
                subj_sess = sess_data
            else:
                subj_sess = sess_data[sess_data['subjid'] == subj]
            plot_datasets = {subj: subj_sess}
            n_groups = 1

        fig, axs = plt.subplots(2, 1, layout='constrained', figsize=(max(6, 1.1*len(response_x_labels[0])), 6))
        fig.suptitle('Response Probabilities ({}){}'.format(subj, plot_suffix))

        genotype_handles = []
        for i, (group, subj_sess) in enumerate(plot_datasets.items()):
            color = 'C{}'.format(i)
            genotype_handles.append(Line2D([], [], color=color, marker='o', linestyle='none', alpha=0.6, label=group))
            if response_groups is None:
                group_responses = {None: subj_sess[subj_sess['choice'] != 'none']}
            else:
                group_subjs = subj_sess['subjid'].unique()
                group_responses = {label: data[data['subjid'].isin(group_subjs)] for label, data in response_groups.items()}

            for label, data in group_responses.items():
                if response_x_cols[0] == 'session_group':
                    data = data.assign(session_group=label)
                marker = group_shapes.get(response_group_titles.get(label), 'o')
                for ax, rate_col, x_col, x_pos, group_x_pos in zip(axs, response_cols, response_x_cols, response_x_pos, response_group_x_pos):
                    rate_trials = data.dropna(subset=[rate_col, x_col])
                    if rate_trials.empty:
                        continue
                    rates = bah.calc_rate_info(rate_trials, rate_col, x_col)
                    x_vals = rates[x_col].map(group_x_pos.get(label, x_pos))
                    ax.errorbar(x_vals, rates['rate'], yerr=bah.convert_rate_err_to_mat(rates),
                                marker=marker, linestyle='none', capsize=4, color=color, alpha=0.6)

        for ax, labels, xlabel in zip(axs, response_x_labels, response_x_titles):
            ax.set_xticks(np.arange(len(labels)), labels)
            ax.set_xlabel(xlabel)
            if labels:
                ax.set_xlim(-0.5, len(labels)-0.5)

        axs[0].set_ylabel('p(Choose High)')
        axs[0].set_ylim(0.35, 1.05)
        axs[0].set_title('Choose High Side')
        axs[1].set_ylabel('p(Choose Left)')
        axs[1].set_ylim(-0.05, 1.05)
        axs[1].set_title('Choose Left')

        if genotype_handles:
            axs[0].legend(handles=genotype_handles, loc='center left', bbox_to_anchor=(1, 0.5))
        if group_shapes:
            group_handles = [Line2D([], [], color='0.25', marker=marker, linestyle='none', label=title)
                             for title, marker in group_shapes.items()]
            axs[1].legend(handles=group_handles, title='Session Group', loc='center left', bbox_to_anchor=(1, 0.5))

        figs[subj].append(fig)

        # SWITCHING PROBABILITIES
        switch_results = {}

        for group, subj_sess in plot_datasets.items():
            subj_sess_ids = np.unique(subj_sess['sessid'])
            subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']

            n_stay_reward_block = {br: {'k': 0, 'n': 0} for br in block_rates}
            n_stay_noreward_block = copy.deepcopy(n_stay_reward_block)

            for sess_id in subj_sess_ids:
                ind_sess = subj_sess_resp[subj_sess_resp['sessid'] == sess_id]

                if len(ind_sess) == 0:
                    continue

                choices = ind_sess['choice'].to_numpy()
                rewarded = ind_sess['rewarded'].to_numpy()[:-1] # ignore last trial since no trial after
                stays = choices[:-1] == choices[1:]
                block_rate = ind_sess['block_prob'].to_numpy()[:-1]

                for br in block_rates:
                    rate_sel = block_rate == br
                    n_stay_reward_block[br]['k'] += sum(rewarded & stays & rate_sel)
                    n_stay_reward_block[br]['n'] += sum(rewarded & rate_sel)
                    n_stay_noreward_block[br]['k'] += sum(~rewarded & stays & rate_sel)
                    n_stay_noreward_block[br]['n'] += sum(~rewarded & rate_sel)

            switch_results[group] = {'n_stay_reward_block': n_stay_reward_block,
                              'n_stay_noreward_block': n_stay_noreward_block}

        # plot results
        # define reusable helper methods
        def comp_p(n_dict): return 0 if n_dict['n'] == 0 else n_dict['k']/n_dict['n']
        def comp_err(n_dict): return abs(utils.binom_cis(n_dict['k'], n_dict['n']) - comp_p(n_dict))

        switch_plot_datasets = {}
        for group, subj_sess in plot_datasets.items():
            group_subjs = subj_sess['subjid'].unique()
            switch_plot_datasets[group] = {label: data[data['subjid'].isin(group_subjs)] for label, data in switch_groups.items()}

        outcome_handles = [Line2D([], [], color='black', marker='o', linestyle='none',
                                  markerfacecolor='black' if rewarded else 'none', label=label)
                           for rewarded, label in [(True, 'Rewarded'), (False, 'Unrewarded')]]
        session_handles = [Line2D([], [], color='black', marker=marker, linestyle='none', label=title)
                           for title, marker in switch_group_shapes.items()]
        legend_handles = []
        for title, handles in [('Genotype', genotype_handles), ('Outcome', outcome_handles), ('Session Group', session_handles)]:
            if handles:
                legend_handles.append(Line2D([], [], linestyle='none', label=title))
                legend_handles.extend(handles)

        fig, axs = plt.subplots(1, 2, layout='constrained', sharey=True,
                                figsize=(max(9, 4+0.6*sum(map(len, switch_x_labels))), max(4, 0.28*len(legend_handles))),
                                gridspec_kw={'width_ratios': [2, 1]})
        fig.suptitle('Switch Probabilities ({}){}'.format(subj, plot_suffix))

        for i, group_datasets in enumerate(switch_plot_datasets.values()):
            color = 'C{}'.format(i)
            for label, data in group_datasets.items():
                marker = switch_group_shapes[switch_group_titles[label]]
                for rewarded in [True, False]:
                    outcome_data = data[data['rewarded'] == rewarded]
                    for ax, x_col, group_x_pos in zip(axs, switch_x_cols, switch_group_x_pos):
                        x_pos = group_x_pos.get(label, {})
                        rate_trials = outcome_data[outcome_data[x_col].isin(x_pos)]
                        if rate_trials.empty:
                            continue
                        rates = bah.calc_rate_info(rate_trials, 'switched', x_col)
                        ax.errorbar(rates[x_col].map(x_pos), rates['rate'], yerr=bah.convert_rate_err_to_mat(rates),
                                    marker=marker, linestyle='none', capsize=4, color=color, alpha=0.6,
                                    markerfacecolor=color if rewarded else 'none')

        for ax, labels, xlabel in zip(axs, switch_x_labels, ['Choice Reward Probability (Block Probs)', 'Block Reward Probability']):
            ax.set_xticks(np.arange(len(labels)), labels)
            ax.set_xlabel(xlabel)
            if labels:
                ax.set_xlim(-0.5, len(labels)-0.5)
            ax.set_ylim(-0.05, 0.6)
        axs[0].set_ylabel('p(Switch)')
        legend = axs[1].legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1, 0.5))
        for entry in legend.get_texts():
            if entry.get_text() in ['Genotype', 'Outcome', 'Session Group']:
                entry.set_fontweight('bold')
        figs[subj].append(fig)

        # plot empirical transition probabilities
        fig, axs = plt.subplots(n_groups, len(switch_groups), layout='constrained', squeeze=False,
                                figsize=(3*len(switch_groups), 2.7*n_groups))
        fig.suptitle('Choice Transition Matrices ({}){}'.format(subj, plot_suffix))
        for i, (group, group_datasets) in enumerate(switch_plot_datasets.items()):
            for j, (label, data) in enumerate(group_datasets.items()):
                ax = axs[i,j]
                data = data.dropna(subset=['chose_high'])
                high = data['chose_high'].to_numpy(dtype=bool)
                switched = data['switched'].to_numpy(dtype=bool)
                counts = np.array([[sum(high & ~switched), sum(high & switched)],
                                   [sum(~high & switched), sum(~high & ~switched)]])
                totals = counts.sum(axis=1, keepdims=True)
                p_mat = np.divide(counts, totals, out=np.full((2,2), np.nan), where=totals>0)
                plot_utils.plot_value_matrix(p_mat, ax=ax, xticklabels=['high', 'low'], yticklabels=['high', 'low'], cbar=False, cmap='vlag')
                ax.set_xlabel('Next Choice')
                ax.set_ylabel('{}\nCurrent Choice'.format(group) if j == 0 else 'Current Choice')
                if i == 0:
                    ax.set_title(label)
        figs[subj].append(fig)


        # Switching probabilities by reward and choice history
        history_group_handles = [Line2D([], [], color='black', marker=marker, linestyle='none', label=label)
                                 for label, marker in history_shapes.items()]
        history_handles = [Line2D([], [], linestyle='none', label='Genotype'), *genotype_handles,
                           Line2D([], [], linestyle='none', label='Session Group'), *history_group_handles]
        legend_lines = sum(handle.get_label().count('\n') + 1 for handle in history_handles)
        for (fig_title, rows), row_x_positions in zip(history_figures, history_x_positions):
            fig_width = max(8, 4+0.34*max(len(labels) for _, _, _, labels in rows))
            fig_height = len(rows) * max(3, 0.75+0.25*legend_lines)
            fig, axs = plt.subplots(len(rows), 1, layout='constrained', sharey=True, figsize=(fig_width, fig_height))
            fig.suptitle('{} ({}){}'.format(fig_title, subj, plot_suffix))

            for ax, (row_title, xlabel, hist_col, labels), group_x_pos in zip(axs, rows, row_x_positions):
                for i, group_datasets in enumerate(switch_plot_datasets.values()):
                    for label, data in group_datasets.items():
                        x_pos = group_x_pos.get(label, {})
                        history_trials = data[data[hist_col].isin(x_pos)]
                        if history_trials.empty:
                            continue
                        rates = bah.calc_rate_info(history_trials, 'switched', hist_col)
                        ax.errorbar(rates[hist_col].map(x_pos), rates['rate'],
                                    yerr=bah.convert_rate_err_to_mat(rates), marker=history_shapes[label], linestyle='none',
                                    capsize=4, color='C{}'.format(i), alpha=0.6)
                ax.set_title(row_title)
                ax.set_xlabel(xlabel)
                ax.set_ylabel('p(Switch)')
                ax.set_xticks(np.arange(len(labels)), labels)
                if len(labels) > 0:
                    ax.set_xlim(-0.5, len(labels)-0.5)
                ax.set_ylim(-0.05, 1.05)
                ax.set_axisbelow(True)
                ax.grid(axis='y')

            legend = axs[0].legend(handles=history_handles, loc='center left', bbox_to_anchor=(1, 0.5))
            for entry in legend.get_texts():
                if entry.get_text() in ['Genotype', 'Session Group']:
                    entry.set_fontweight('bold')
            figs[subj].append(fig)

        ## Simple summary of choice behavior

        if plot_simple_summary:
            # p(Choose High)
            fig = plt.figure(layout='constrained', figsize=(6, 3))
            fig.suptitle('Choice Probabilities ({}){}'.format(subj, plot_suffix))
            gs = GridSpec(1, 2, figure=fig, width_ratios=[3,4])

            ax = fig.add_subplot(gs[0, 0])

            for group, subj_sess in plot_datasets.items():
                subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']
                data = bah.calc_rate_info(subj_sess_resp, 'chose_high', 'block_prob')
                x_labels = data['block_prob']
                x_vals = np.arange(len(x_labels))

                ax.errorbar(x_vals, data['rate'], yerr=bah.convert_rate_err_to_mat(data), fmt='o', capsize=4, label=group)

            ax.set_ylabel('p(Choose High)')
            ax.set_xlabel('Reward Rates')
            ax.set_xticks(x_vals, x_labels)
            ax.set_xlim(-0.5, len(x_vals)-0.5)
            ax.set_ylim(0.35, 1.05)
            ax.set_title('Choose High Side')

            # p(Stay)
            ax = fig.add_subplot(gs[0, 1])

            x_vals = np.arange(len(block_rates))
            x_labels = ['{0}%'.format(br) for br in block_rates]

            for i, (group, result) in enumerate(switch_results.items()):
                stay_reward_vals = [comp_p(result['n_stay_reward_block'][br]) for br in block_rates]
                stay_reward_err = np.asarray([comp_err(result['n_stay_reward_block'][br]) for br in block_rates]).T
                stay_noreward_vals = [comp_p(result['n_stay_noreward_block'][br]) for br in block_rates]
                stay_noreward_err = np.asarray([comp_err(result['n_stay_noreward_block'][br]) for br in block_rates]).T

                ax.errorbar(x_vals, stay_reward_vals, yerr=stay_reward_err, fmt='o', capsize=4, label='Rewarded, {}'.format(group), color='C{}'.format(i))
                ax.errorbar(x_vals, stay_noreward_vals, yerr=stay_noreward_err, fmt='o', capsize=4, label='Unrewarded, {}'.format(group),
                            color='C{}'.format(i), markerfacecolor='white')

            ax.set_ylabel('p(Stay)')
            ax.set_xlabel('Reward Rates')
            ax.set_xticks(x_vals, x_labels)
            ax.set_xlim(-0.5, len(x_vals)-0.5)
            ax.set_ylim(np.round(np.max([np.min(stay_noreward_vals)-0.1, -0.05]), 2), 1.05)
            ax.legend()
            ax.set_title('Choose Previous Side')

            figs[subj].append(fig)

    return figs


# %% Choice Probabilities over trials

def analyze_trial_choice_behavior(sess_data, plot_simple_summary=False, meta_subj=True, ind_subj=True,
                                  plot_suffix='', plot_avg_block=True, subj_groups=None):

    comp_lines = ['-', '--', '..', '-.']
    subj_ids = []
    if ind_subj:
        subj_ids.extend(np.unique(sess_data['subjid']).tolist())
    if meta_subj:
        subj_ids.append('all')

    figs = {s: [] for s in subj_ids}

    block_rates = np.sort(sess_data['block_prob'].unique())

    for subj in subj_ids:
        # For the meta-subject, optionally split into groups
        if subj == 'all' and subj_groups is not None:
            plot_datasets = {group: sess_data[sess_data['subjid'].isin(group_subjs)]
                             for group, group_subjs in subj_groups.items()}
            n_groups = len(subj_groups.items())
        else:
            if subj == 'all':
                subj_sess = sess_data
            else:
                subj_sess = sess_data[sess_data['subjid'] == subj]
            plot_datasets = {subj: subj_sess}
            n_groups = 1

        results = {}

        for group, subj_sess in plot_datasets.items():
            subj_sess_ids = np.unique(subj_sess['sessid'])
            subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']

            # Investigate how animals choose to stay/switch their response
            # Probability of choosing high port/getting reward pre and post block change by block reward
            # probability of getting reward leading up to stay/switch by port probability (high/low)
            # numbers of low/high reward rate choices in a row that are rewarded/unrewarded/any
            n_away = 10
            p_choose_high_blocks = {br: {'pre': [], 'post': []} for br in block_rates}
            p_choose_high_blocks['all'] = []

            n_before_switch = {br: {'pre': [], 'post': []} for br in block_rates}

            reward_choices = ['high', 'low', 'all']
            p_reward_switch = {c: {'stay': [], 'switch': []} for c in reward_choices}
            p_reward_switch_blocks = {br: {c: {'stay': [], 'switch': []} for c in reward_choices} for br in block_rates}

            sequence_counts = {r: {br: [] for br in block_rates} for r in ['high', 'low']}
            unrew_sequence_counts = {r: {br: [] for br in block_rates} for r in ['high', 'low']}
            get_seq_counts = lambda x: utils.get_sequence_lengths(x)[True] if np.sum(x) > 0 else []

            for sess_id in subj_sess_ids:
                ind_sess = subj_sess_resp[subj_sess_resp['sessid'] == sess_id]

                if len(ind_sess) == 0:
                    continue

                rewarded = ind_sess['rewarded'].to_numpy()
                choices = ind_sess['choice'].to_numpy()
                stays = choices[:-1] == choices[1:]
                block_rate = ind_sess['block_prob'].to_numpy()
                high_choice = ind_sess['chose_high'].to_numpy()
                block_switch_idxs = np.where(np.diff(ind_sess['block_num']) != 0)[0] + 1
                pre_switch_rates = block_rate[block_switch_idxs-1]
                post_switch_rates = block_rate[block_switch_idxs]

                # block changes by pre and post change block reward
                for i, switch_idx in enumerate(block_switch_idxs):
                    pre_br = pre_switch_rates[i]
                    post_br = post_switch_rates[i]

                    choose_high_switch = np.full(n_away*2, np.nan)
                    if i == 0:
                        pre_switch_mask_dist = np.minimum(n_away, switch_idx)
                    else:
                        pre_switch_mask_dist = np.minimum(n_away, switch_idx - block_switch_idxs[i-1])

                    if i == len(block_switch_idxs)-1:
                        post_switch_mask_dist = np.minimum(n_away, len(ind_sess) - switch_idx)
                    else:
                        post_switch_mask_dist = np.minimum(n_away, block_switch_idxs[i+1] - switch_idx)

                    choose_high_switch[n_away-pre_switch_mask_dist : n_away+post_switch_mask_dist] = high_choice[switch_idx-pre_switch_mask_dist : switch_idx+post_switch_mask_dist]

                    p_choose_high_blocks[pre_br]['pre'].append(choose_high_switch)
                    p_choose_high_blocks[post_br]['post'].append(choose_high_switch)
                    p_choose_high_blocks['all'].append(choose_high_switch)

                    # count number of trials before switch after block switch
                    n_stays_post_switch = 0
                    chose_low = ~high_choice[switch_idx]
                    while chose_low:
                        n_stays_post_switch += 1
                        if (switch_idx + n_stays_post_switch) == len(high_choice):
                            break
                        chose_low = ~high_choice[switch_idx + n_stays_post_switch]

                    n_before_switch[pre_br]['pre'].append(n_stays_post_switch)
                    n_before_switch[post_br]['post'].append(n_stays_post_switch)

                # probability of reward before a stay/switch decision
                # first construct reward matrix where center column is the current trial, starting from second trial
                nan_buffer = np.full(n_away-1, np.nan)
                buff_rewarded = np.concatenate((nan_buffer, rewarded, nan_buffer))
                reward_mat = np.hstack([buff_rewarded[i:-n_away*2+i+1, None] if i<n_away*2-1 else buff_rewarded[i:, None] for i in range(n_away*2)])
                # group by choice across all blocks
                for choice_type in reward_choices:
                    match choice_type:
                        case 'high':
                            sel = high_choice[1:] == True
                        case 'low':
                            sel = high_choice[1:] == False
                        case 'all':
                            sel = np.full_like(high_choice[1:], True)

                    p_reward_switch[choice_type]['stay'].append(reward_mat[sel & stays, :])
                    p_reward_switch[choice_type]['switch'].append(reward_mat[sel & ~stays, :])

                # group by block of prior choice, excluding second trials
                rem_second_trials = ind_sess['block_trial'][:-1] != 2
                for br in block_rates:
                    rate_sel = (block_rate[:-1] == br) & rem_second_trials
                    for choice_type in reward_choices:
                        match choice_type:
                            case 'high':
                                sel = high_choice[1:] == True
                            case 'low':
                                sel = high_choice[1:] == False
                            case 'all':
                                sel = np.full_like(high_choice[1:], True)

                        p_reward_switch_blocks[br][choice_type]['stay'].append(reward_mat[rate_sel & sel & stays, :])
                        p_reward_switch_blocks[br][choice_type]['switch'].append(reward_mat[rate_sel & sel & ~stays, :])

                # sequence counts before a switch
                high_stays = stays & high_choice[:-1]
                low_stays = stays & ~high_choice[:-1]
                for br in block_rates:
                    rate_sel = block_rate[:-1] == br
                    sequence_counts['high'][br].extend(get_seq_counts(high_stays & rate_sel))
                    sequence_counts['low'][br].extend(get_seq_counts(low_stays & rate_sel))

                # unrewarded sequence counts before a switch
                high_stays = stays & high_choice[:-1] & ~rewarded[:-1]
                low_stays = stays & ~high_choice[:-1] & ~rewarded[:-1]
                for br in block_rates:
                    rate_sel = block_rate[:-1] == br
                    unrew_sequence_counts['high'][br].extend(get_seq_counts(high_stays & rate_sel))
                    unrew_sequence_counts['low'][br].extend(get_seq_counts(low_stays & rate_sel))

            results[group] = {
                    'p_choose_high_blocks': p_choose_high_blocks,
                    'n_before_switch': n_before_switch,
                    'p_reward_switch': p_reward_switch,
                    'p_reward_switch_blocks': p_reward_switch_blocks,
                    'sequence_counts': sequence_counts,
                    'unrew_sequence_counts': unrew_sequence_counts}

        # plot switching information
        fig = plt.figure(layout='constrained', figsize=(16, 7))
        fig.suptitle('Switching Metrics ({}){}'.format(subj, plot_suffix))
        gs = GridSpec(2, 4, figure=fig)

        x = np.arange(-n_away, n_away)

        # p choose high grouped by prior block rate
        ax = fig.add_subplot(gs[0,0])
        plot_utils.plot_x0line(ax=ax)

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                raw_mat = np.asarray(result['p_choose_high_blocks'][br]['pre'])
                avg, err = bah.get_rate_avg_err(raw_mat)
                plot_utils.plot_shaded_error(x, avg, err, ax=ax, label='{}%, {}'.format(br, group),
                                             color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

            if plot_avg_block:
                ax.plot(x, np.nanmean(np.asarray(result['p_choose_high_blocks']['all']), axis=0), dashes=[4,4],
                        color='C{}'.format(i), label='all, {}'.format(group), alpha=0.7)

        ax.set_xlabel('Trials from block switch')
        ax.set_ylabel('p(Choose High)')
        ax.set_title('Choose High by Pre-switch Reward Rates')
        ax.set_xlim(-6, n_away-1)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc='lower left', title='Reward Rates')

        # p choose high by next block rate
        ax = fig.add_subplot(gs[1,0])
        plot_utils.plot_x0line(ax=ax)

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                raw_mat = np.asarray(result['p_choose_high_blocks'][br]['post'])
                avg, err = bah.get_rate_avg_err(raw_mat)
                plot_utils.plot_shaded_error(x, avg, err, ax=ax, label='{}%, {}'.format(br, group),
                                             color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

            if plot_avg_block:
                ax.plot(x, np.nanmean(np.asarray(result['p_choose_high_blocks']['all']), axis=0), dashes=[4,4],
                        color='C{}'.format(i), label='all, {}'.format(group), alpha=0.7)

        ax.set_xlabel('Trials from block switch')
        ax.set_ylabel('p(Choose High)')
        ax.set_title('Choose High by Post-switch Reward Rates')
        ax.set_xlim(-6, n_away-1)
        ax.set_ylim(-0.05, 1.05)

        # # p reward for stays
        # ax = fig.add_subplot(gs[0,1])
        # plot_utils.plot_x0line(ax=ax)
        # for choice_type in reward_choices:
        #     raw_mat = np.vstack(p_reward_switch[choice_type]['stay'])
        #     avg, err = bah.get_rate_avg_err(raw_mat)
        #     if choice_type == 'all':
        #         ax.plot(x, avg, dashes=[4,4], c='k', label=choice_type)
        #     else:
        #         plot_utils.plot_shaded_error(x, avg, err, ax=ax, label=choice_type)

        # ax.set_xlabel('Trials from decision to stay')
        # ax.set_ylabel('p(Reward)')
        # ax.set_title('Reward Probability Before Stay Choices')
        # ax.set_xlim(-6, 6)
        # ax.set_ylim(-0.05, 1.05)
        # ax.legend(loc='lower left', title='Choice Port\nReward Rate')

        # # p reward for switches
        # ax = fig.add_subplot(gs[1,1])
        # plot_utils.plot_x0line(ax=ax)
        # for choice_type in reward_choices:
        #     raw_mat = np.vstack(p_reward_switch[choice_type]['switch'])
        #     avg, err = bah.get_rate_avg_err(raw_mat)
        #     if choice_type == 'all':
        #         ax.plot(x, avg, dashes=[4,4], c='k', label=choice_type)
        #     else:
        #         plot_utils.plot_shaded_error(x, avg, err, ax=ax, label=choice_type)

        # ax.set_xlabel('Trials from decision to switch')
        # ax.set_ylabel('p(Reward)')
        # ax.set_title('Reward Probability Before Switch Choices')
        # ax.set_xlim(-6, 6)
        # ax.set_ylim(-0.05, 1.05)

        # histograms of choices sequence length before switch after block change
        ax = fig.add_subplot(gs[0,1])

        # Use common bins across groups
        sequence_lengths = np.concatenate([
            np.concatenate([result['n_before_switch'][br][direction] for br in block_rates])
            for result in results.values()
            for direction in ['pre', 'post']
        ])

        max_len = int(np.ceil(np.percentile(sequence_lengths, 98)))

        hist_args = {'histtype': 'step', 'density': True, 'cumulative': True, 'bins': max_len, 'range': (0, max_len)}

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                ax.hist(result['n_before_switch'][br]['pre'], **hist_args, label='{}, {}'.format(br, group),
                        color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

        ax.set_xlabel('# Trials after Block Switch')
        ax.set_ylabel('Cumulative Proportion')
        ax.set_title('Trials to Switch - Pre-switch Rates')
        ax.set_xlim(-0.5, max_len)
        ax.legend(loc='lower right', title='Reward Rates')

        ax = fig.add_subplot(gs[1,1])
        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                ax.hist(result['n_before_switch'][br]['post'], **hist_args, label='{}, {}'.format(br, group),
                        color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

        ax.set_xlabel('# Trials after Block Switch')
        ax.set_ylabel('Cumulative Proportion')
        ax.set_title('Trials to Switch - Post-switch Rates')
        ax.set_xlim(-0.5, max_len)

        # p reward for stays by block rate
        ax = fig.add_subplot(gs[0,2])
        plot_utils.plot_x0line(ax=ax)

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                raw_mat = np.vstack(result['p_reward_switch_blocks'][br]['all']['stay'])
                avg, err = bah.get_rate_avg_err(raw_mat)
                plot_utils.plot_shaded_error(x, avg, err, ax=ax, label='{}%, {}'.format(br, group),
                                             color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

        ax.set_xlabel('Trials from decision to stay')
        ax.set_ylabel('p(Reward)')
        ax.set_title('Reward Probability Before Stay Choices')
        ax.set_xlim(-6, 6)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc='lower left', title='Reward Rates')

        # p reward for switches by block rate
        ax = fig.add_subplot(gs[1,2])
        plot_utils.plot_x0line(ax=ax)

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                raw_mat = np.vstack(result['p_reward_switch_blocks'][br]['all']['switch'])
                avg, err = bah.get_rate_avg_err(raw_mat)
                plot_utils.plot_shaded_error(x, avg, err, ax=ax, label='{}%, {}'.format(br, group),
                                             color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

        ax.set_xlabel('Trials from decision to switch')
        ax.set_ylabel('p(Reward)')
        ax.set_title('Reward Probability Before Switch Choices')
        ax.set_xlim(-6, 6)
        ax.set_ylim(-0.05, 1.05)

        # histograms of sequence lengths
        # high choices, same side
        ax = fig.add_subplot(gs[0,3])

        # Use common bins across groups
        sequence_lengths = np.concatenate([
            np.concatenate([result['unrew_sequence_counts'][choice][br] for br in block_rates])
            for result in results.values()
            for choice in ['high', 'low']
        ])

        max_len = int(np.ceil(np.percentile(sequence_lengths, 98)))

        hist_args = {'histtype': 'step', 'density': True, 'cumulative': True, 'bins': max_len, 'range': (1, max_len)}

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                ax.hist(result['unrew_sequence_counts']['high'][br], **hist_args, label='{}, {}'.format(br, group),
                        color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

        ax.set_xlabel('# Trials')
        ax.set_ylabel('Cumulative Proportion')
        ax.set_title('Unrewarded High Choice Sequence Lengths')
        ax.set_xlim(0.5, max_len)
        ax.legend(loc='lower right', title='Reward Rates')

        # low choices, same side
        ax = fig.add_subplot(gs[1,3])

        for i, (group, result) in enumerate(results.items()):
            for j, br in enumerate(block_rates):
                ax.hist(result['unrew_sequence_counts']['low'][br], **hist_args, label='{}, {}'.format(br, group),
                        color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

        ax.set_xlabel('# Trials')
        ax.set_ylabel('Cumulative Proportion')
        ax.set_title('Unrewarded Low Choice Sequence Lengths')
        ax.set_xlim(0.5, max_len)

        figs[subj].append(fig)

        # Simple Summary
        if plot_simple_summary:

            fig, axs = plt.subplots(1, 2, figsize=(7,3), layout='constrained')
            fig.suptitle('Choice Probabilities Over Trials ({}){}'.format(subj, plot_suffix))

            # left plot is average p(choose high) aligned to block switches
            ax = axs[0]
            plot_utils.plot_x0line(ax=ax)

            for i, (group, result) in enumerate(results.items()):
                for j, br in enumerate(block_rates):
                    raw_mat = np.asarray(result['p_choose_high_blocks'][br]['post'])
                    avg, err = bah.get_rate_avg_err(raw_mat)
                    plot_utils.plot_shaded_error(x, avg, err, ax=ax, label='{}%, {}'.format(br, group),
                                                 color='C{}'.format(i), linestyle=comp_lines[j], alpha=0.7)

                if plot_avg_block:
                    raw_mat = np.asarray(result['p_choose_high_blocks']['all'])
                    avg, err = bah.get_rate_avg_err(raw_mat)
                    plot_utils.plot_shaded_error(x, avg, err, ax=ax, dashes=[4,4], color='C{}'.format(i), label='all, {}'.format(group), alpha=0.7)

            ax.set_xlabel('Trials from block switch')
            ax.set_ylabel('p(Choose High)')
            ax.set_title('Choose High at Block Switch')
            ax.set_xlim(-6, n_away-1)
            ax.set_ylim(-0.05, 1.05)
            ax.legend(title='Reward Rates')


            # right plot is reward probability aligned to switching choices
            ax = axs[1]
            plot_utils.plot_x0line(ax=ax)

            for i, (group, result) in enumerate(results.items()):
                for j, choice in enumerate(['stay', 'switch']):
                    raw_mat = np.vstack(result['p_reward_switch']['all'][choice])
                    avg, err = bah.get_rate_avg_err(raw_mat)
                    plot_utils.plot_shaded_error(x, avg, err, ax=ax, color='C{}'.format(i), linestyle=comp_lines[j],
                                                 label='{}, {}'.format(choice, group), alpha=0.7)

            ax.set_xlabel('Trials from current choice')
            ax.set_ylabel('p(Reward)')
            ax.set_title('Reward Probability Before Choice')
            ax.set_xlim(-6, 6)
            ax.set_ylim(-0.05, 1.05)
            ax.legend(loc='lower left', title='Choice')

            figs[subj].append(fig)

    return figs


# %% Choice Regressions

def logit_regress_side_choice(sess_data, n_back=5, separate_block_rates=True, include_unreward=True, separate_winstay_loseswitch=True,
                              include_full_interaction=False, plot_cis=True, ind_subj=True, meta_subj=True, plot_suffix='', subj_groups=None):

    subj_ids = []
    if ind_subj:
        subj_ids.extend(np.unique(sess_data['subjid']).tolist())
    if meta_subj:
        subj_ids.append('all')

    block_rates = np.sort(sess_data['block_prob'].unique())

    reg_groups = ['All']
    if separate_block_rates:
        reg_groups.extend(block_rates)

    for subj in subj_ids:
        # For the meta-subject, optionally split into groups
        if subj == 'all' and subj_groups is not None:
            plot_datasets = {group: sess_data[sess_data['subjid'].isin(group_subjs)]
                             for group, group_subjs in subj_groups.items()}
        else:
            if subj == 'all':
                subj_sess = sess_data
            else:
                subj_sess = sess_data[sess_data['subjid'] == subj]
            plot_datasets = {subj: subj_sess}

        results = {}

        for group, subj_sess in plot_datasets.items():
            subj_sess_ids = np.unique(subj_sess['sessid'])
            subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']

            label_list = []

            if include_full_interaction:
                label_list.append('left/rewarded ({})')
                label_list.append('left/unrewarded ({})')
                #label_list.append('right/rewarded ({})')
                label_list.append('right/unrewarded ({})')
            else:
                if include_unreward:
                    if separate_winstay_loseswitch:
                        # including choice leads to a degenerate model
                        label_list.append('rewarded/stay ({})')
                        label_list.append('unrewarded/switch ({})')
                    else:
                        label_list.append('choice ({})')
                        label_list.append('win-stay/lose-switch ({})')
                else:
                    label_list.append('choice ({})')
                    label_list.append('rewarded/stay ({})')

            predictor_labels = utils.flatten([[label.format(i) for label in label_list] for i in range(-1, -n_back-1, -1)])

            reg_results = {}

            for reg_group in reg_groups:

                predictor_mat = []
                choice_mat = [] # will be 1 for choose left, 0 for choose right
                # choices need to be binary for the outcome in order for the model fitting to work
                # doesn't change outcome of fit if 0/1 or -1/+1

                # build predictor matrix
                for sess_id in subj_sess_ids:
                    ind_sess = subj_sess_resp[subj_sess_resp['sessid'] == sess_id]

                    if len(ind_sess) == 0:
                        continue

                    # reshape variables to columns [:,None]
                    rewarded = ind_sess['rewarded'].to_numpy()[:,None].astype(int)
                    unrewarded = (~ind_sess['rewarded'].to_numpy()[:,None]).astype(int)
                    chose_left = (ind_sess['choice'].to_numpy()[:,None] == 'left').astype(int)
                    chose_right = (ind_sess['choice'].to_numpy()[:,None] == 'right').astype(int)
                    # keep copy with choices as 1/0 for outcome matrix
                    choice_outcome = chose_left.copy()
                    # reformat choices to be -1/+1 for right/left predictors
                    choices = chose_left.copy()
                    choices[choices == 0] = -1
                    # create win-stay/lose_switch predictors of -1/+1 based on choice and outcome (-1 for rewarded/right or unrewarded/left and vice versa)
                    winstay = rewarded.copy()
                    winstay[winstay == 0] = -1
                    winstay = winstay * choices
                    # create rewarded/unrewarded only predictors +1/-1 for left/right for each outcome
                    rew_only = rewarded * choices # +1/-1 for rewarded left/right trials, 0 for unrewarded
                    unrew_only = unrewarded * choices * -1 # -1/+1 for unrewarded left/right trials, 0 for rewarded

                    # make buffered predictor vectors to build predictor matrix
                    buffer = np.full((n_back-1,1), 0)
                    buff_choices = np.concatenate((buffer, choices))
                    buff_reward = np.concatenate((buffer, rewarded))
                    buff_winstay = np.concatenate((buffer, winstay))
                    buff_rew_only = np.concatenate((buffer, rew_only))
                    buff_unrew_only = np.concatenate((buffer, unrew_only))
                    buff_left_rew = np.concatenate((buffer, chose_left*rewarded))
                    buff_right_rew = np.concatenate((buffer, chose_right*rewarded))
                    buff_left_unrew = np.concatenate((buffer, chose_left*unrewarded))
                    buff_right_unrew = np.concatenate((buffer, chose_right*unrewarded))

                    # build predictor and outcome matrices
                    if reg_group == 'All':

                        choice_mat.append(choice_outcome[1:])

                        # construct list of predictors to stack into matrix
                        predictor_list = []
                        if include_full_interaction:
                            predictor_list.append(buff_left_rew)
                            predictor_list.append(buff_left_unrew)
                            #predictor_list.append(buff_right_rew)
                            predictor_list.append(buff_right_unrew)
                        else:
                            if include_unreward:
                                if separate_winstay_loseswitch:
                                    predictor_list.append(buff_rew_only)
                                    predictor_list.append(buff_unrew_only)
                                else:
                                    predictor_list.append(buff_choices)
                                    predictor_list.append(buff_winstay)
                            else:
                                predictor_list.append(buff_choices)
                                predictor_list.append(buff_rew_only)

                        # construct n-back matrix of predictors
                        sess_mat = np.hstack([np.hstack([pred[i:-n_back+i] for pred in predictor_list])
                                                  for i in range(n_back-1, -1, -1)])
                        predictor_mat.append(sess_mat)
                    else:
                        block_rate = ind_sess['block_prob'].to_numpy()
                        block_sel = block_rate == reg_group

                        if sum(block_sel) == 0:
                            continue

                        # find block probability transitions
                        block_trans_idxs = np.where(np.diff(block_sel))[0]+1
                        block_trans_idxs = np.insert(block_trans_idxs, 0, 0)
                        block_trans_idxs = np.append(block_trans_idxs, len(ind_sess))

                        for j in range(len(block_trans_idxs)-1):
                            # only build matrices if this is the start of the block
                            if block_sel[block_trans_idxs[j]]:

                                # always ignore the first trial in the block
                                choice_mat.append(choice_outcome[block_trans_idxs[j]+1:block_trans_idxs[j+1]+1])

                                # construct n-back matrices for choice/outcome pairs
                                block_choices = buff_choices[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_reward = buff_reward[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_winstay = buff_winstay[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_rew_only = buff_rew_only[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_unrew_only = buff_unrew_only[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_left_rew = buff_left_rew[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_left_unrew = buff_left_unrew[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_right_rew = buff_right_rew[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                                block_right_unrew = buff_right_unrew[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]

                                predictor_list = []
                                if include_full_interaction:
                                    predictor_list.append(block_left_rew)
                                    predictor_list.append(block_left_unrew)
                                    #predictor_list.append(block_right_rew)
                                    predictor_list.append(block_right_unrew)
                                else:
                                    if include_unreward:
                                        if separate_winstay_loseswitch:
                                            predictor_list.append(block_rew_only)
                                            predictor_list.append(block_unrew_only)
                                        else:
                                            predictor_list.append(block_choices)
                                            predictor_list.append(block_winstay)
                                    else:
                                        predictor_list.append(block_choices)
                                        predictor_list.append(block_rew_only)

                                # construct n-back matrix of predictors
                                block_mat = np.hstack([np.hstack([pred[i:-n_back+i] for pred in predictor_list])
                                                          for i in range(n_back-1, -1, -1)])

                                predictor_mat.append(block_mat)

                if not any(len(predictors) for predictors in predictor_mat):
                    continue
                predictor_mat = np.vstack(predictor_mat)
                choice_mat = np.vstack(choice_mat).reshape(-1)

                print('Subject {} Regression Results for {} trials:'.format(subj, reg_group))

                # clf = lm.LogisticRegression().fit(predictor_mat, choice_mat)
                # print('Regression, L2 penalty')
                # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
                # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
                # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

                # clf = lm.LogisticRegressionCV(cv=10).fit(predictor_mat, choice_mat)
                # print('Cross-validated regression, L2 penalty')
                # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
                # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
                # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

                # clf = lm.LogisticRegression(penalty='l1', solver='liblinear').fit(predictor_mat, choice_mat)
                # print('Regression, L1 penalty')
                # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
                # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
                # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

                # clf = lm.LogisticRegressionCV(cv=10, penalty='l1', solver='liblinear').fit(predictor_mat, choice_mat)
                # print('Cross-validated regression, L1 penalty')
                # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
                # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
                # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

                predictors = pd.DataFrame(predictor_mat, columns=predictor_labels)
                predictors = sm.add_constant(predictors)
                fit_res = sm.Logit(choice_mat, predictors).fit()
                print(fit_res.summary())
                # mfx = fit_res.get_margeff()
                # print(mfx.summary())
                reg_results[reg_group] = fit_res

            results[group] = reg_results

        # plot regression coefficients over trials back
        if not any(results.values()):
            continue
        overlay_groups = len(results) > 1
        fig_width = 4*len(reg_groups) + (2 if overlay_groups else 0)
        fig, axs = plt.subplots(1, len(reg_groups), layout='constrained', figsize=(fig_width, 4), sharey=True, squeeze=False)
        fig.suptitle('Left Choice Regression Coefficients ({}){}'.format(subj, plot_suffix))

        group_shapes = _session_group_shapes(results)
        comp_lines = ['-', '--', ':', '-.']
        group_styles = {group: comp_lines[i] if i < len(comp_lines) else (0, (i+1, 2, 1, 2))
                        for i, group in enumerate(results)}
        pred_labels = [label.replace(' ({})', '') for label in label_list]
        x_vals = np.arange(n_back)+1

        for ax, reg_group in zip(axs[0], reg_groups):
            title = 'Block Rate: {}'.format(reg_group)
            ax.set_title(title if overlay_groups else '{}, {}'.format(title, next(iter(results))))
            plot_utils.plot_dashlines(0, dir='h', ax=ax)
            for subj_group, reg_results in results.items():
                if reg_group not in reg_results:
                    continue
                fit_res = reg_results[reg_group]
                params = fit_res.params
                cis = fit_res.conf_int(0.05) if plot_cis else None
                marker = group_shapes[subj_group]
                linestyle = group_styles[subj_group]

                # plot constant
                key = 'const'
                bias_err = np.abs(cis.loc[key,:] - params[key]).to_numpy()[:,None] if plot_cis else None
                ax.errorbar(0, params[key], yerr=bias_err, marker=marker, linestyle='none', capsize=4, color='C0', label='bias')

                for i, pred_label in enumerate(pred_labels, 1):
                    pred_row_labels = [label for label in params.index if pred_label == re.sub(r' \(.*\)', '', label)]
                    pred_params = params[pred_row_labels].to_numpy()
                    pred_err = np.abs(cis.loc[pred_row_labels,:].to_numpy() - pred_params[:,None]).T if plot_cis else None
                    ax.errorbar(x_vals, pred_params, yerr=pred_err, marker=marker, linestyle=linestyle,
                                capsize=4, color='C{}'.format(i), label=pred_label)

            ax.set_ylabel('Coefficient')
            ax.set_xlabel('Trials Back')
            ax.tick_params(labelbottom=True, labelleft=True)
            if not overlay_groups and ax.containers:
                ax.legend(loc='best')

        if overlay_groups:
            legend_handles = [Line2D([], [], linestyle='none', label='Coefficient')]
            legend_handles.extend(Line2D([], [], color='C{}'.format(i), marker='o', linestyle='none', label=label)
                                  for i, label in enumerate(['bias', *pred_labels]))
            legend_handles.append(Line2D([], [], linestyle='none', label='Subject Group'))
            legend_handles.extend(Line2D([], [], color='black', marker=group_shapes[group], linestyle=linestyle, label=group)
                                  for group, linestyle in group_styles.items())
            legend = axs[0,-1].legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1, 0.5))
            for entry in legend.get_texts():
                if entry.get_text() in ['Coefficient', 'Subject Group']:
                    entry.set_fontweight('bold')


def logit_regress_stay_choice(sess_data, n_back=5, separate_block_rates=True, fit_switches=False, include_unreward=False, include_choice=True,
                              include_diff_choice=True, include_interaction=True, include_full_interaction=False, plot_cis=True, ind_subj=True, meta_subj=True, plot_suffix=''):

    label_order = []
    if include_unreward:
        label_order.append('reward 1/-1')
    else:
        label_order.append('reward 1/0')

    if include_full_interaction:
        label_order.extend(['same/rewarded', 'same/unrewarded', 'diff/unrewarded']) #'diff/rewarded'
    else:
        if include_choice:
            if include_diff_choice:
                label_order.append('same choice 1/-1')
            else:
                label_order.append('same choice 1/0')

        if include_interaction:
            label_order.append('choice x reward')

    subj_ids = []
    if ind_subj:
        subj_ids.extend(np.unique(sess_data['subjid']).tolist())
    if meta_subj:
        subj_ids.append('all')

    for subj in subj_ids:
        if subj == 'all':
            subj_sess = sess_data
        else:
            subj_sess = sess_data[sess_data['subjid'] == subj]

        subj_sess_ids = np.unique(subj_sess['sessid'])
        subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']

        block_rates = np.sort(subj_sess_resp['block_prob'].unique())

        reg_groups = ['All']
        if separate_block_rates:
            reg_groups.extend(block_rates)

        reg_results = []

        for reg_group in reg_groups:

            predictor_mat = []
            choice_mat = [] # will be 1 for stay, 0 for switch
            # choices need to be binary for the outcome in order for the model fitting to work
            # doesn't change outcome of fit if 0/1 or -1/+1

            # build predictor matrix
            for sess_id in subj_sess_ids:
                ind_sess = subj_sess_resp[subj_sess_resp['sessid'] == sess_id]

                if len(ind_sess) == 0:
                    continue

                # reshape variables to columns [:,None]
                rewarded = ind_sess['rewarded'].to_numpy().astype(int)
                unrewarded = (~ind_sess['rewarded'].to_numpy()).astype(int)
                rew_unrew = rewarded.copy()
                rew_unrew[unrewarded == 1] = -1
                choices = ind_sess['choice'].to_numpy()
                stays = (choices[:-1] == choices[1:]).astype(int)
                switches = (choices[:-1] != choices[1:]).astype(int)

                # make buffered predictor vectors to build predictor matrix
                buffer = np.full(n_back-1, 0)
                buff_reward = np.concatenate((buffer, rewarded))
                buff_unreward = np.concatenate((buffer, unrewarded))
                buff_choices = np.concatenate((buffer, choices))
                buff_rew_unrew = np.concatenate((buffer, rew_unrew))

                # create same/diff predictors for each n-back step
                same_sides = {}
                diff_sides = {}
                same_diff_sides = {}
                for i in range(n_back-2, -1, -1):
                    same_sides[i-n_back] = (buff_choices[i:-n_back+i] == buff_choices[n_back-1:-1]).astype(int)
                    diff_sides[i-n_back] = (buff_choices[i:-n_back+i] != buff_choices[n_back-1:-1]).astype(int)
                    same_diff_sides[i-n_back] = same_sides[i-n_back].copy()
                    same_diff_sides[i-n_back][diff_sides[i-n_back] == 1] = -1

                # build predictor and outcome matrices
                if reg_group == 'All':

                    if fit_switches:
                        choice_mat.append(switches[:,None])
                    else:
                        choice_mat.append(stays[:,None])

                    # construct list of predictors to stack into matrix
                    predictors = {}

                    if include_full_interaction:
                        if include_unreward:
                            predictors['reward 1/-1 (-1)'] = buff_rew_unrew[n_back-1:-1]
                        else:
                            predictors['reward 1/0 (-1)'] = buff_reward[n_back-1:-1]

                        predictors.update({'same/rewarded ({})'.format(i-n_back): same_sides[i-n_back]*buff_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                        predictors.update({'same/unrewarded ({})'.format(i-n_back): same_sides[i-n_back]*buff_unreward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                        #predictors.update({'diff/rewarded ({})'.format(i-n_back): diff_sides[i-n_back]*buff_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                        predictors.update({'diff/unrewarded ({})'.format(i-n_back): diff_sides[i-n_back]*buff_unreward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                    else:
                        if include_unreward:
                            predictors.update({'reward 1/-1 ({})'.format(i-n_back): buff_rew_unrew[i:-n_back+i] for i in range(n_back-1, -1, -1)})
                        else:
                            predictors.update({'reward 1/0 ({})'.format(i-n_back): buff_reward[i:-n_back+i] for i in range(n_back-1, -1, -1)})

                        if include_choice:
                            if include_diff_choice:
                                predictors.update({'same choice 1/-1 ({})'.format(i-n_back): same_diff_sides[i-n_back] for i in range(n_back-2, -1, -1)})
                            else:
                                predictors.update({'same choice 1/0 ({})'.format(i-n_back): same_sides[i-n_back] for i in range(n_back-2, -1, -1)})

                        if include_interaction:
                            if include_unreward:
                                if include_diff_choice:
                                    predictors.update({'choice x reward ({})'.format(i-n_back): same_diff_sides[i-n_back]*buff_rew_unrew[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                else:
                                    predictors.update({'choice x reward ({})'.format(i-n_back): same_sides[i-n_back]*buff_rew_unrew[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                            else:
                                if include_diff_choice:
                                    predictors.update({'choice x reward ({})'.format(i-n_back): same_diff_sides[i-n_back]*buff_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                else:
                                    predictors.update({'choice x reward ({})'.format(i-n_back): same_sides[i-n_back]*buff_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})

                    # construct n-back matrix of predictors
                    sess_mat = pd.DataFrame(predictors)
                    predictor_mat.append(sess_mat)
                else:
                    block_rate = ind_sess['block_prob'].to_numpy()
                    block_sel = block_rate == reg_group

                    if sum(block_sel) == 0:
                        continue

                    # find block probability transitions
                    block_trans_idxs = np.where(np.diff(block_sel))[0]+1
                    block_trans_idxs = np.insert(block_trans_idxs, 0, 0)
                    block_trans_idxs = np.append(block_trans_idxs, len(ind_sess))

                    for j in range(len(block_trans_idxs)-1):
                        # only build matrices if this is the start of the block
                        if block_sel[block_trans_idxs[j]]:

                            # always ignore the first trial in the block
                            if fit_switches:
                                choice_mat.append(switches[block_trans_idxs[j]:block_trans_idxs[j+1]][:,None])
                            else:
                                choice_mat.append(stays[block_trans_idxs[j]:block_trans_idxs[j+1]][:,None])

                            # construct n-back matrices for choice/outcome pairs
                            block_reward = buff_reward[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                            block_unreward = buff_unreward[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]
                            block_rew_unrew = buff_rew_unrew[block_trans_idxs[j]:block_trans_idxs[j+1]+n_back]

                            # create same/diff predictors for each n-back step
                            block_same_sides = {k: v[block_trans_idxs[j]:block_trans_idxs[j+1]] for k,v in same_sides.items()}
                            block_diff_sides = {k: v[block_trans_idxs[j]:block_trans_idxs[j+1]] for k,v in diff_sides.items()}
                            block_same_diff_sides = {k: v[block_trans_idxs[j]:block_trans_idxs[j+1]] for k,v in same_diff_sides.items()}

                            predictors = {}

                            if include_full_interaction:
                                if include_unreward:
                                    predictors['reward 1/-1 (-1)'] = block_rew_unrew[n_back-1:-1]
                                else:
                                    predictors['reward 1/0 (-1)'] = block_reward[n_back-1:-1]

                                predictors.update({'same/rewarded ({})'.format(i-n_back): block_same_sides[i-n_back]*block_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                predictors.update({'same/unrewarded ({})'.format(i-n_back): block_same_sides[i-n_back]*block_unreward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                #predictors.update({'diff/rewarded ({})'.format(i-n_back): block_diff_sides[i-n_back]*block_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                predictors.update({'diff/unrewarded ({})'.format(i-n_back): block_diff_sides[i-n_back]*block_unreward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                            else:
                                if include_unreward:
                                    predictors.update({'reward 1/-1 ({})'.format(i-n_back): block_rew_unrew[i:-n_back+i] for i in range(n_back-1, -1, -1)})
                                else:
                                    predictors.update({'reward 1/0 ({})'.format(i-n_back): block_reward[i:-n_back+i] for i in range(n_back-1, -1, -1)})

                                if include_choice:
                                    if include_diff_choice:
                                        predictors.update({'same choice 1/-1 ({})'.format(i-n_back): block_same_diff_sides[i-n_back] for i in range(n_back-2, -1, -1)})
                                    else:
                                        predictors.update({'same choice 1/0 ({})'.format(i-n_back): block_same_sides[i-n_back] for i in range(n_back-2, -1, -1)})

                                if include_interaction:
                                    if include_unreward:
                                        if include_diff_choice:
                                            predictors.update({'choice x reward ({})'.format(i-n_back): block_same_diff_sides[i-n_back]*block_rew_unrew[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                        else:
                                            predictors.update({'choice x reward ({})'.format(i-n_back): block_same_sides[i-n_back]*block_rew_unrew[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                    else:
                                        if include_diff_choice:
                                            predictors.update({'choice x reward ({})'.format(i-n_back): block_same_diff_sides[i-n_back]*block_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})
                                        else:
                                            predictors.update({'choice x reward ({})'.format(i-n_back): block_same_sides[i-n_back]*block_reward[i:-n_back+i] for i in range(n_back-2, -1, -1)})

                            block_mat = pd.DataFrame(predictors)
                            predictor_mat.append(block_mat)

            predictor_mat = pd.concat(predictor_mat)
            choice_mat = np.vstack(choice_mat).reshape(-1)

            print('Subject {} Regression Results for {} trials:'.format(subj, reg_group))

            # clf = lm.LogisticRegression().fit(predictor_mat, choice_mat)
            # print('Regression, L2 penalty')
            # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
            # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
            # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

            # clf = lm.LogisticRegressionCV(cv=10).fit(predictor_mat, choice_mat)
            # print('Cross-validated regression, L2 penalty')
            # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
            # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
            # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

            # clf = lm.LogisticRegression(penalty='l1', solver='liblinear').fit(predictor_mat, choice_mat)
            # print('Regression, L1 penalty')
            # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
            # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
            # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

            # clf = lm.LogisticRegressionCV(cv=10, penalty='l1', solver='liblinear').fit(predictor_mat, choice_mat)
            # print('Cross-validated regression, L1 penalty')
            # print(np.concatenate((clf.intercept_, clf.coef_[0]))[:,None])
            # print('Accuracy: {}%'.format(clf.score(predictor_mat, choice_mat)*100))
            # print('R2: {}\n'.format(r2_score(choice_mat, clf.predict(predictor_mat))))

            predictor_mat = sm.add_constant(predictor_mat)
            fit_res = sm.Logit(choice_mat, predictor_mat).fit()
            print(fit_res.summary())
            # mfx = fit_res.get_margeff()
            # print(mfx.summary())
            reg_results.append(fit_res)

        # plot regression coefficients over trials back
        fig, axs = plt.subplots(1, len(reg_groups), layout='constrained', figsize=(4*len(reg_groups), 4), sharey=True)
        fig.suptitle('Choice Regression Coefficients by Block Reward Rate ({}){}'.format(subj, plot_suffix))

        for i, group in enumerate(reg_groups):

            fit_res = reg_results[i]
            params = fit_res.params
            cis = fit_res.conf_int(0.05)

            ax = axs[i]
            ax.set_title('Block Rate: {}'.format(group))
            plot_utils.plot_dashlines(0, dir='h', ax=ax)

            # plot constant
            key = 'const'
            if plot_cis:
                ax.errorbar(0, params[key], yerr=np.abs(cis.loc[key,:] - params[key]).to_numpy()[:,None], fmt='o', capsize=4, label='bias')
            else:
                ax.errorbar(0, params[key], fmt='o', label='bias')

            row_labels = params.index.to_numpy()
            for j, pred_label in enumerate(label_order):
                pred_row_labels = [label for label in row_labels if pred_label == re.sub(r' \(.*\)', '', label)]
                pred_x_vals = [-int(match.group(1)) for label in pred_row_labels if (match := re.search(r'\((-?\d+)\)', label))]

                pred_params = params[pred_row_labels].to_numpy()
                pred_cis = cis.loc[pred_row_labels,:].to_numpy()

                if plot_cis:
                    ax.errorbar(pred_x_vals, pred_params, yerr=np.abs(pred_cis - pred_params[:,None]).T, fmt='o-', capsize=4, label=pred_label)
                else:
                    ax.errorbar(pred_x_vals, pred_params, fmt='o-', label=pred_label)

            if i == 0:
                ax.set_ylabel('Regresssion Coefficient for Staying with Same Choice')
            ax.set_xlabel('Trials Back')
            ax.legend(loc='best')



# %% Time-related Behavioral Effects

def analyze_choice_time_effects(sess_data, time_col, time_bin_edges, ind_subj=True, meta_subj=True, plot_suffix=''):
    # look at relationship between previous reward and future choice (stay/switch) based on how long it took to start the next trial

    subj_ids = []
    if ind_subj:
        subj_ids.extend(np.unique(sess_data['subjid']).tolist())
    if meta_subj:
        subj_ids.append('all')

    # get bins output by pandas for indexing
    bins = pd.IntervalIndex.from_breaks(time_bin_edges)

    for subj in subj_ids:
        if subj == 'all':
            subj_sess = sess_data
        else:
            subj_sess = sess_data[sess_data['subjid'] == subj]

        subj_sess_ids = np.unique(subj_sess['sessid'])
        subj_sess_resp = subj_sess[subj_sess['choice'] != 'none']

        # create structures to accumulate event data across sessions
        stay_reward = {'k': np.zeros(len(bins)), 'n': np.zeros(len(bins))}
        stay_noreward = copy.deepcopy(stay_reward)

        for sess_id in subj_sess_ids:
            ind_sess = subj_sess_resp[subj_sess_resp['sessid'] == sess_id]

            if len(ind_sess) == 0:
                continue

            time_bins = pd.cut(ind_sess[time_col], bins)[1:] # ignore first trial time since no trial before

            choices = ind_sess['choice'].to_numpy()
            stays = choices[:-1] == choices[1:]
            rewarded = ind_sess['rewarded'].to_numpy()[:-1] # ignore last trial reward since no trial after

            for i, b in enumerate(bins):
                bin_sel = time_bins == b
                stay_reward['k'][i] += sum(rewarded & stays & bin_sel)
                stay_reward['n'][i] += sum(rewarded & bin_sel)
                stay_noreward['k'][i] += sum(~rewarded & stays & bin_sel)
                stay_noreward['n'][i] += sum(~rewarded & bin_sel)

        # plot results
        # define reusable helper methods
        def comp_p(n_dict): return n_dict['k']/n_dict['n']
        def comp_err(n_dict): return abs(np.array([utils.binom_cis(n_dict['k'][i], n_dict['n'][i]) for i in range(len(n_dict['k']))]) - comp_p(n_dict)[:,None])

        # calculate rates
        stay_reward_vals = comp_p(stay_reward)
        stay_reward_err = comp_err(stay_reward).T
        stay_noreward_vals = comp_p(stay_noreward)
        stay_noreward_err = comp_err(stay_noreward).T

        # calculate trial distribution
        total_trials = np.sum(stay_reward['n'] + stay_noreward['n'])
        rel_reward = stay_reward['n']/total_trials
        rel_unreward = stay_noreward['n']/total_trials

        # x = (bin_edges[:-1] + bin_edges[1:])/2
        # x[-1] = t_thresh
        x = np.arange(len(bins))
        x_labels = ['{:.0f} - {:.0f}'.format(b.left, b.right) for b in bins]

        fig, axs = plt.subplots(2, 1, layout='constrained', figsize=(7, 6), height_ratios=[3,2])

        fig.suptitle('Stay Probabilities by Trial Latency ({}){}'.format(subj, plot_suffix))

        ax = axs[0]
        ax.set_title('Stay Probabilities')

        ax.errorbar(x, stay_reward_vals, yerr=stay_reward_err, fmt='o', capsize=4, label='Rewarded')
        ax.errorbar(x, stay_noreward_vals, yerr=stay_noreward_err, fmt='o', capsize=4, label='Unrewarded')
        ax.set_ylabel('p(stay)')
        ax.set_xlabel('Next Trial Latency (s)')
        ax.set_xticks(x, x_labels)
        ax.set_ylim(0.35, 1.05)
        ax.grid(axis='y')
        ax.legend(loc='best')

        ax = axs[1]
        ax.set_title('Trial Distribution')

        plot_utils.plot_stacked_bar([rel_reward, rel_unreward], value_labels=['Rewarded', 'Unrewarded'], x_labels=x_labels, ax=ax)
        ax.set_ylabel('Proportion of Total Trials')
        ax.set_xlabel('Next Trial Latency (s)')
        ax.legend(loc='best')




# %% Session Choice Plotting Methods

def plot_session_choices(sess_data, title_prefix='', n_sess=np.inf, plot_by_trial=False, ):
    # Choice bar coordinates are the start, unrewarded tip, and rewarded tip.
    rewarded_bar_height = 0.4
    right_y, left_y = 0, 1
    half_height = rewarded_bar_height / 2
    choice_y = {'right': (right_y+half_height, right_y, right_y-half_height),
                'left': (left_y-half_height, left_y, left_y+half_height)}

    block_label_y = 1.4
    y_limits = (-0.3, 1.6)

    sess_ids = sess_data['sessid'].unique()
    if n_sess < len(sess_ids):
        sess_ids = sess_ids[:n_sess]

    sort_col = 'trial' if plot_by_trial else 'trialtime'
    for sess_id in sess_ids:
        trial_data = sess_data[sess_data['sessid'] == sess_id].sort_values(sort_col, kind='stable')
        if plot_by_trial:
            trial_x = choice_x = trial_data['trial'].to_numpy()
        else:
            trial_x = bah.get_beh_trial_start_ts(trial_data)[sess_id]
            choice_x = trial_x
            if 'response_time' in trial_data:
                response_times = pd.to_numeric(trial_data['response_time'], errors='coerce').fillna(0).to_numpy(dtype=float)
                choice_x = trial_x + response_times

        # get block transitions
        block_start_sel = trial_data['block_trial'].eq(1).fillna(False).to_numpy(dtype=bool, copy=True)
        block_start_sel[0] = True
        block_switch_x = np.append(trial_x[block_start_sel], max(trial_x[-1], np.max(choice_x)))
        block_rates = trial_data.loc[block_start_sel, 'side_prob']
        if 'high_side' in trial_data:
            left_high = trial_data.loc[block_start_sel, 'high_side'].eq('left')
        else:
            side_probs = block_rates.str.partition('/')
            left_high = pd.to_numeric(side_probs[0], errors='coerce') > pd.to_numeric(side_probs[2], errors='coerce')

        fig, ax = plt.subplots(figsize=(12,3), layout='constrained')
        fig.suptitle('{}Session {}'.format(title_prefix, sess_id))
        ax.set_xlabel('Trial Number' if plot_by_trial else 'Time (s)')
        if plot_by_trial:
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set_title('Choices')
        ax.set_yticks([right_y, left_y], labels=['Chose Right', 'Chose Left'])
        ax.set_ylim(*y_limits)
        ax.margins(x=0.01)

        _draw_choices(trial_data, choice_x, choice_y, ax)
        _draw_blocks(block_switch_x, block_rates, left_high.fillna(False), block_label_y, ax)


def _draw_choices(trial_data, choice_x, choice_y, ax):
    rewarded = trial_data['rewarded'].eq(True).fillna(False).to_numpy(dtype=bool)
    choice_outcome_lines = np.full((2, len(trial_data)), np.nan)
    for side, (start_y, unrewarded_y, rewarded_y) in choice_y.items():
        side_sel = trial_data['choice'].eq(side).fillna(False).to_numpy(dtype=bool)
        choice_outcome_lines[0,side_sel] = start_y
        choice_outcome_lines[1,side_sel] = np.where(rewarded[side_sel], rewarded_y, unrewarded_y)

    choice_sel = ~np.isnan(choice_outcome_lines[0,:])
    ax.vlines(x=choice_x[choice_sel], ymin=choice_outcome_lines[0,choice_sel], ymax=choice_outcome_lines[1,choice_sel],
              color='gray', label='Choices')


def _draw_blocks(block_switch_x, block_rates, left_high, block_label_y, ax):
    for start, end, shade in zip(block_switch_x[:-1], block_switch_x[1:], left_high):
        if shade:
            ax.axvspan(start, end, color='gray', alpha=0.3, zorder=0)
    block_switch_mids = np.diff(block_switch_x)/2 + block_switch_x[:-1]

    for idx, rate in zip(block_switch_mids, block_rates):
        ax.text(idx, block_label_y, rate, horizontalalignment='center', fontsize=10)

    ax.update_datalim([[block_switch_x[0], 0], [block_switch_x[-1], 0]], updatey=False)
    ax.autoscale_view(scaley=False)
