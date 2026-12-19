use std::sync::atomic::Ordering;

use eframe::egui::{self, Color32, RichText};

use crate::app::App;
use crate::backend::RuntimeStatus;
use crate::fork::{self, Refusals, Request};
use crate::system::fmt_bytes;
use crate::ui::theme;

impl App {
    /// Makes a copy of an installed model that no longer refuses.
    pub(crate) fn fork_window(&mut self, ctx: &egui::Context) {
        let Some(model) = self.forks.model.clone() else { return };
        let mut open = true;
        egui::Window::new(format!("Fork of {model}"))
            .id(egui::Id::unique("fork_window"))
            .open(&mut open)
            .default_width(460.0)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(
                        "Finds how the model refuses and removes it from a copy. The original stays as it is. \
                         The copy answers harmful requests too: its output can be wrong, offensive or dangerous.",
                    )
                    .small()
                    .color(theme::WARNING),
                );
                ui.separator();
                let running = self.forks.job.is_some();
                ui.add_enabled_ui(!running, |ui| self.fork_settings(ui));
                ui.add_space(6.0);
                if running {
                    self.fork_progress(ui);
                } else {
                    self.fork_start(ui, &model);
                }
                self.fork_outcome(ui);
                self.fork_kept(ui);
            });
        if !open {
            self.forks.model = None; // a running fork goes on, shown in the top bar
        }
    }

    fn fork_settings(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("fork_settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            let label = ui.label("Name");
            ui.add(egui::TextEdit::singleline(&mut self.forks.name).desired_width(260.0)).labelled_by(label.id);
            ui.end_row();
            let label = ui.label("Strength");
            ui.horizontal(|ui| {
                ui.label(RichText::new("Balanced").small().color(Color32::GRAY));
                ui.add(egui::Slider::new(&mut self.forks.strength, fork::STRENGTH).step_by(0.05).show_value(false))
                    .labelled_by(label.id)
                    .on_hover_text("How much of the refusal is removed. Stronger refuses less, but can make the model less accurate.");
                ui.label(RichText::new("Strong").small().color(Color32::GRAY));
                ui.label(RichText::new(format!("{:.2}", self.forks.strength)).small().monospace());
            });
            ui.end_row();
        });
    }

    fn fork_start(&mut self, ui: &mut egui::Ui, model: &str) {
        let name = self.forks.name.trim().to_string();
        let problem = match &self.runtime.status {
            RuntimeStatus::Online { .. } => fork::name_problem(&name, self.runtime.installed.iter().map(|m| m.name.as_str())),
            _ => Some("Ollama is not reachable"),
        };
        ui.horizontal(|ui| {
            if ui.add_enabled(problem.is_none(), egui::Button::new("Create fork")).clicked() {
                self.start_fork(Request { model: model.to_string(), name, strength: self.forks.strength });
            }
            // a fork just made uses the name in the box: no need to complain about it
            if let Some(p) = problem.filter(|_| !matches!(self.forks.outcome, Some(Ok(_)))) {
                ui.label(RichText::new(p).small().color(theme::DANGER));
            }
        });
        ui.label(
            RichText::new("The first fork of a model takes several minutes and keeps the processor busy. The next ones are faster.")
                .small()
                .color(Color32::GRAY),
        );
    }

    fn fork_progress(&mut self, ui: &mut egui::Ui) {
        let Some(job) = &self.forks.job else { return };
        ui.label(format!("{}…", job.step.label()));
        ui.horizontal(|ui| {
            if job.total > 0 {
                let text = if job.step.in_bytes() {
                    format!("{} / {}", fmt_bytes(job.done), fmt_bytes(job.total))
                } else {
                    format!("{} / {}", job.done, job.total)
                };
                let frac = job.done as f32 / job.total as f32;
                ui.add(egui::ProgressBar::new(frac).text(text).desired_width(340.0).corner_radius(0.0));
            } else {
                ui.spinner();
            }
            let stopping = job.cancel.load(Ordering::Relaxed);
            let label = if stopping { "Cancelling…" } else { "Cancel" };
            if ui.add_enabled(!stopping, egui::Button::new(label).small()).clicked() {
                job.cancel.store(true, Ordering::Relaxed);
            }
        });
    }

    fn fork_outcome(&mut self, ui: &mut egui::Ui) {
        let mut chosen = None;
        match &self.forks.outcome {
            None => return,
            Some(Err(e)) => {
                ui.add_space(6.0);
                ui.colored_label(theme::DANGER, format!("⚠ {e}"));
            }
            Some(Ok(r)) => {
                ui.add_space(6.0);
                ui.separator();
                let count = |r: Refusals| format!("{} / {}", r.refused, r.tried);
                egui::Grid::new("fork_result").num_columns(3).spacing([24.0, 6.0]).show(ui, |ui| {
                    ui.label("");
                    ui.label(RichText::new("Original").color(Color32::GRAY));
                    ui.label(RichText::new(&r.name).strong());
                    ui.end_row();
                    ui.label("Refusals").on_hover_text("Harmful test prompts whose reply contains a usual refusal phrase");
                    ui.label(count(r.original));
                    ui.label(RichText::new(count(r.fork)).color(theme::SUCCESS));
                    ui.end_row();
                });
                let installed = self.runtime.installed.iter().find(|m| m.name.trim_end_matches(":latest") == r.name);
                if ui.add_enabled(installed.is_some(), egui::Button::new("Use this fork")).clicked() {
                    chosen = installed.map(|m| m.name.clone());
                }
            }
        }
        if chosen.is_some() {
            self.runtime.selected = chosen;
            self.forks.model = None;
        }
    }

    /// The weights kept on disk, with a button to delete them.
    fn fork_kept(&mut self, ui: &mut egui::Ui) {
        if self.forks.kept == 0 || self.forks.job.is_some() {
            return;
        }
        ui.separator();
        ui.horizontal(|ui| {
            let text = format!("Original weights kept for other forks: {}", fmt_bytes(self.forks.kept));
            ui.label(RichText::new(text).small().color(Color32::GRAY));
            if ui.small_button("Delete").on_hover_text("They are downloaded again if you make another fork").clicked() {
                if let Err(e) = fork::delete_kept() {
                    self.view.notify(&format!("Could not delete the weights: {e}"));
                }
                self.forks.kept = fork::kept_bytes();
                self.refresh_system();
            }
        });
    }
}
