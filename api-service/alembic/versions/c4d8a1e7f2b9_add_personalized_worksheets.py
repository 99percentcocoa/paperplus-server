"""add worksheet_batches; worksheets can be linked to one student and one batch

A personalized worksheet is printed for exactly one student (name on the sheet, no handwritten
roll number), so worksheets.student_id lets a scan's worksheet_id identify the student. Existing
worksheets keep NULLs in both columns; the unique (student_id, batch_id) constraint never collides
on NULLs.

Revision ID: c4d8a1e7f2b9
Revises: b3f1c2d4e5a6
Create Date: 2026-10-25 12:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision = 'c4d8a1e7f2b9'
down_revision = 'b3f1c2d4e5a6'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'worksheet_batches',
        sa.Column('batch_id', sa.Integer(), nullable=False),
        sa.Column('project_code', sa.String(), nullable=False),
        sa.Column('name', sa.String(), nullable=False),
        sa.Column('worksheet_type', sa.String(), nullable=False),
        sa.Column('language', sa.String(), nullable=True),
        sa.Column('params', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['project_code'], ['projects.project_code']),
        sa.PrimaryKeyConstraint('batch_id'),
    )
    op.create_index(op.f('ix_worksheet_batches_project_code'), 'worksheet_batches', ['project_code'])

    op.add_column('worksheets', sa.Column('student_id', sa.String(), nullable=True))
    op.add_column('worksheets', sa.Column('batch_id', sa.Integer(), nullable=True))
    op.create_index(op.f('ix_worksheets_student_id'), 'worksheets', ['student_id'])
    op.create_index(op.f('ix_worksheets_batch_id'), 'worksheets', ['batch_id'])
    op.create_foreign_key('worksheets_student_id_fkey', 'worksheets', 'students', ['student_id'], ['student_id'])
    op.create_foreign_key('worksheets_batch_id_fkey', 'worksheets', 'worksheet_batches', ['batch_id'], ['batch_id'])
    op.create_unique_constraint('uq_worksheets_student_batch', 'worksheets', ['student_id', 'batch_id'])


def downgrade() -> None:
    op.drop_constraint('uq_worksheets_student_batch', 'worksheets', type_='unique')
    op.drop_constraint('worksheets_batch_id_fkey', 'worksheets', type_='foreignkey')
    op.drop_constraint('worksheets_student_id_fkey', 'worksheets', type_='foreignkey')
    op.drop_index(op.f('ix_worksheets_batch_id'), table_name='worksheets')
    op.drop_index(op.f('ix_worksheets_student_id'), table_name='worksheets')
    op.drop_column('worksheets', 'batch_id')
    op.drop_column('worksheets', 'student_id')
    op.drop_index(op.f('ix_worksheet_batches_project_code'), table_name='worksheet_batches')
    op.drop_table('worksheet_batches')
