using System;
using System.Windows.Forms;
using Cognex.InSight;
using Cognex.InSight.Controls.Display;
using System.Drawing;

namespace PH2_Out_Tray_Panel_Insp
{
    public partial class frmMain : Form{

        private Camera _camera;
        private Inspector _inspector;
        private bool _connecting = false;

        public frmMain(){
            InitializeComponent();
            InitializeInspector();
        }

        private void InitializeInspector(){
            _camera = new Camera(csvInSightDisplay1);
            _inspector = new Inspector(_camera);
            _inspector.StatusChanged += UpdateStatus;
            _inspector.ErrorOccurred += ShowError;
        }

        private void Form1_Load(object sender, EventArgs e)





    }


}
