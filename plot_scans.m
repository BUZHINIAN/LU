%% Fig. 5.2. Run this script to open an editable MATLAB figure.
here = fileparts(mfilename('fullpath'));
D = load(fullfile(here,'plotdata','source_data.mat'),'te','xe','ve','tfield','xfield','vfield');
site = 101;                          % one-based experimental position
target_um = -160;                    % nearest point on FEM receiver line
x = D.xe(:); xf = D.xfield(:)*1e6;
[~,node] = min(abs(xf-target_um));
idx = 200:800;
t = (D.te(idx)-D.te(idx(1)))*1e9;
v = 1e3*(D.ve(idx,:)-mean(D.ve(idx,:),1));
tf = D.tfield(1:1201)*1e9;
w = D.vfield(1:1201,:)*1e15;
assert(size(v,2)==numel(x) && size(w,2)==numel(xf))
figure('Name','Fig5_2','Color','white','Position',[80 80 1190 805])
tiledlayout(2,2,'TileSpacing','compact','Padding','compact')
M = interp1([0 .25 .5 .75 1],[.02 .19 .38;.41 .67 .81;.97 .97 .97;.84 .38 .30;.40 0 .12],linspace(0,1,255));
for row = 1:2
    if row==1
        xx=x; tt=t; zz=v; ix=site; vlab='Voltage (mV)'; ylab='Scan position (mm)';
        at='(a) Measured A-scan'; bt='(b) Measured B-scan'; pos=sprintf('%.3f mm',x(site));
    else
        xx=xf; tt=tf; zz=w; ix=node; vlab='Displacement (fm)'; ylab='Surface coordinate (μm)';
        at='(c) Simulated A-scan'; bt='(d) Simulated B-scan'; pos=sprintf('%g μm',xf(node));
    end
    ax=nexttile;
    plot(tt,zz(:,ix),'Color',[.08 .33 .55],'LineWidth',1.15)
    title(at,'FontWeight','normal'); ylabel(vlab)
    text(.96,.93,pos,'Units','normalized','HorizontalAlignment','right')
    bx=nexttile;
    imagesc(tt,xx,zz.');axis xy;hold on
    bound=max(abs(zz(:)));caxis([-bound bound]);colormap(bx,M)
    yline(xx(ix),'w','LineWidth',2);yline(xx(ix),'k--','LineWidth',1.1)
    cb=colorbar;cb.Label.String=vlab;cb.FontName='Times New Roman';
    title(bt,'FontWeight','normal');ylabel(ylab)
    for panel=[ax bx]
        xlabel(panel,'Time in window (ns)');xlim(panel,[0 120]);xticks(panel,0:20:120)
        set(panel,'FontName','Times New Roman','FontSize',14,'Box','on','Layer','top')
    end
end
set(findall(gcf,'-property','FontName'),'FontName','Times New Roman')
out=fullfile(here,'..','figures','Fig5_2_MATLAB');
savefig(gcf,[out '.fig'])
exportgraphics(gcf,[out '.png'],'Resolution',400)
