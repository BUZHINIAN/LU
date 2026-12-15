% Editable MATLAB figures from actual CSV logs; no synthetic smoothing or IQR.
% Run from any directory. Main experiment is the default.
script_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(script_dir));
out_dir = fullfile(root_dir,'outputs','small_sample_heads');
T = readtable(fullfile(out_dir,'curve_means.csv'));
set(groot,'defaultAxesFontName','Times New Roman');
set(groot,'defaultTextFontName','Times New Roman');
set(groot,'defaultAxesFontSize',11);
figure('Color','w','Position',[100 100 1000 380]);
tiledlayout(1,2,'TileSpacing','compact');
nexttile; plot(T.epoch,T.train_loss,'LineWidth',1.5); hold on;
plot(T.epoch,T.validation_loss,'LineWidth',1.5);
xlabel('Epoch'); ylabel('Smooth L1 loss'); title('(a) Loss');
legend('Training','Validation','Box','off'); box on;
nexttile; plot(T.epoch,T.train_mae_um,'LineWidth',1.5); hold on;
plot(T.epoch,T.validation_mae_um,'LineWidth',1.5);
xlabel('Epoch'); ylabel('MAE (\mum)'); title('(b) Thickness error');
legend('Training','Validation','Box','off'); box on;
savefig(gcf,fullfile(out_dir,'figures','training_matlab.fig'));
exportgraphics(gcf,fullfile(out_dir,'figures','training_matlab.pdf'),'ContentType','vector');

